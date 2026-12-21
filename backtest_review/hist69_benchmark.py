"""B1: 69-day continuous v2 historical benchmark (2026-03-19 to 2026-06-30) for 159915.SZ.

Sample role: historical_benchmark_2026h1 (read-only cross-period diagnostic).
Strictly locked to <= 2026-06-30; never touches Jul-Aug training, Sep val, or Oct holdout.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
from datetime import date
from decimal import Decimal as D
import gc
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arbbench.panel import ETF
from arbbench.protocol import CONFIGS, ROOT
from backtest_review import account_run, phase_run as ph, phase_stream
from backtest_review.exposure_gate import GateEntry
from backtest_review.pilot_input import require
from hft_platform.arb import runner as arb_runner
from hft_platform.arb.pcf import PCFSnapshot, load_pcf
from hft_platform.data import DEPTH, ORDER, TRADE
import yaml

ARMS = ("base", "fresh", "fresh_gate2")
START_DAY = "20260319"
END_DAY = "20260630"
RICE = Path("/mnt/nas/data/riceQuant/whole_history")
NAS = Path("/mnt/nas")
INPUT = {
    "order": ORDER,
    "trade": TRADE,
    "quote": (*DEPTH, "pre_close", "price", "acc_volume", "trade_count"),
}


def load_69_days(history_csv: Path) -> list[tuple[str, str]]:
    rows = []
    with history_csv.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = r["day"]
            if START_DAY <= d <= END_DAY:
                require(r["status"] == "qa_pass" and r["version"] == "v2", f"bad day {d}")
                rows.append((d, r["partition"]))
    rows.sort()
    require(len(rows) == 69 and rows[0][0] == START_DAY and rows[-1][0] == END_DAY,
            f"expected 69 days, got {len(rows)}")
    return rows


def load_calendar_2026() -> list[str]:
    cal = []
    with (RICE / "trading_calendar/2026.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = r["trade_date"].replace("-", "")
            if d <= END_DAY:
                cal.append(d)
    return sorted(cal)


def build_pcfs(days: list[str], work_dir: Path) -> dict[str, dict]:
    day_set = set(days)
    paths = []
    for name in ("etf_cash_components", "etf_components"):
        src = RICE / name / "2026.csv"
        rows = []
        with src.open("rb", buffering=2**20) as f:
            header = next(csv.reader([f.readline().decode("utf-8-sig")]))
            for raw in f:
                if raw[:10] > b"2026-06-30":
                    break
                if raw[11:22] != b"159915.XSHE":
                    continue
                if raw[:10].decode().replace("-", "") not in day_set:
                    continue
                row = dict(zip(header, next(csv.reader([raw.decode()])), strict=True))
                rows.append({k: v or None for k, v in row.items()})
        out = work_dir / f"{name}_2026h1.parquet"
        pq.write_table(pa.Table.from_pylist(rows), out)
        paths.append(out)
    return {d: load_pcf(ETF, d, *paths).to_dict() for d in days}


def extract_table(folder: Path, kind: str, symbols: set[str]) -> pl.DataFrame:
    path = folder / f"{kind}.parquet"
    codes = sorted(symbols)
    values = pa.array(codes)
    cols = ["wind_code", "ts", *INPUT[kind]]
    with pq.ParquetFile(path) as reader:
        idx = reader.schema.names.index("wind_code")
        groups = []
        for j in range(reader.num_row_groups):
            stat = reader.metadata.row_group(j).column(idx).statistics
            if stat and stat.has_min_max:
                i = bisect_left(codes, stat.min)
                if i == len(codes) or codes[i] > stat.max:
                    continue
            groups.append(j)
        parts = []
        for b in reader.iter_batches(32768, row_groups=groups, columns=cols, use_threads=False):
            x = b.filter(pc.is_in(b.column("wind_code"), value_set=values))
            if x.num_rows:
                parts.append(x)
        require(parts, f"empty {kind} in {folder}")
        table = pa.Table.from_batches(parts)
    return pl.from_arrow(table)


def load_config(day: str):
    require(START_DAY <= day <= END_DAY, f"date lock violation: {day}")
    cfg = arb_runner.ArbRunConfig.model_validate(
        yaml.safe_load((CONFIGS / "arb_159915.yaml").read_text(encoding="utf-8-sig"))
    )
    require(cfg.risk.max_unhedged_notional == 5_000_000 and cfg.execution.equity_grid_ns == 10**9, "config")
    return cfg


def run_month(month: str, month_days: list[tuple[str, str]], pcfs: dict[str, dict],
              cal_dates: list[date], tmp_root: Path, dest: Path):
    if (dest / f"month_{month}.json").exists():
        print(f"[{month}] reusing existing {(dest / f'month_{month}.json').name}", flush=True)
        return month
    due = lambda d, n: cal_dates[cal_dates.index(d) + n] if cal_dates.index(d) + n < len(cal_dates) else date(2099, 1, 1)
    accounts = {arm: ph.MultiAssetPortfolio(ph.pilot.CAPITAL) for arm in ARMS}
    prev = dict.fromkeys(ARMS, D(ph.pilot.CAPITAL))
    high = prev.copy()
    result = {}

    for day, partition in month_days:
        require(START_DAY <= day <= END_DAY, f"date lock violation: {day}")
        pcf = PCFSnapshot.from_dict(pcfs[day])
        cfg = load_config(day)
        params = dict(cfg.strategy.params, min_premium_bps=1, min_discount_bps=1,
                      exit_mode="residual", rejection_retry_ns=5_000_000_000)
        extra = set().union(*(p.last_marks for p in accounts.values())) - set(pcf.all_symbols())
        quote_syms = set(pcf.all_symbols()) | extra
        src_folder = NAS / partition

        with TemporaryDirectory(dir=tmp_root) as td:
            tpath = Path(td)
            extract_table(src_folder, "order", {ETF}).write_parquet(tpath / "etf_order.parquet")
            extract_table(src_folder, "trade", {ETF}).write_parquet(tpath / "etf_trade.parquet")
            extract_table(src_folder, "quote", quote_syms).write_parquet(tpath / "basket_quotes.parquet")

            before = deepcopy(accounts)
            sessions = []
            for arm in ARMS:
                p = accounts[arm]
                p.rollover_day()
                p.peak_cash_used = p.initial_cash - p.cash_available
                s = account_run.Session(
                    [], pcf, p, ph.CreationRedemptionEngine(settlement_date=due),
                    GateEntry(arm, params), ph.FeeSchedule(), ph.ArbRiskGuard(cfg.risk),
                    etf_mode="l3_fifo", equity_grid_ns=cfg.execution.equity_grid_ns,
                )
                sessions.append(s)
            scan = account_run.Feed(sessions, params)
            for s in sessions:
                s.strategy.feed, s.strategy.session = scan, s
            phase_stream.run(sessions, phase_stream.stream(tpath, pcf, extra), scan.deliver)

        day_rows = {}
        for arm, s in zip(ARMS, sessions, strict=True):
            st = s.strategy
            now = ph.account(s, before[arm], prev[arm])
            d = now["daily"]
            prev[arm] = d["equity"]
            draw = D(0)
            for sample in s.equity_curve:
                high[arm] = max(high[arm], sample["equity"])
                draw = max(draw, high[arm] - sample["equity"])
            p = s.portfolio
            pending = [i for i in p.pending_settlements if not i.settled
                       and i.announced_amount is None and i.kind.endswith("_CASH_SUB")]
            d.update(
                drawdown=draw,
                unconfirmed=len(pending),
                reprice=sum(i.signed_value() - i.signed_value(p.last_marks) for i in pending),
            )
            subs_eod = [
                dict(symbol=i.symbol, opened=i.trade_date, shares=i.shares,
                     reference=str(i.reference_amount),
                     value=str(i.signed_value(p.last_marks)))
                for i in pending
            ]
            day_rows[arm] = dict(
                daily=d, stats=dict(st.stats),
                opens=account_run.details(s, now["trades"]),
                subs_eod=subs_eod if day == month_days[-1][0] else [],
            )
            st.session = st.feed = None
        result[day] = day_rows
        gc.collect()
        print(f"[{month}] {day} rounds={[day_rows[a]['daily']['rounds'] for a in ARMS]} "
              f"rej={[day_rows[a]['daily']['rejections'] for a in ARMS]}", flush=True)

    ph.save(dest, f"month_{month}", result)
    return month


def compute_t1_vwap_delta(subs_list: list[dict], cal_iso: list[str]) -> tuple[D, int, int]:
    if not subs_list:
        return D(0), 0, 0
    needed = set()
    for r in subs_list:
        code, mkt = r["symbol"].split(".")
        needed.add(f"{code}.{'XSHE' if mkt == 'SZ' else 'XSHG'}")
    bars = defaultdict(dict)
    with (RICE / "stock_bar_1d/2026.csv").open() as f:
        for row in csv.DictReader(f):
            d = row["trade_date"]
            if d < "2026-03-19" or d > "2026-06-30":
                continue
            oid = row["order_book_id"]
            if oid in needed:
                vol = float(row["volume"]) if row["volume"] else 0.0
                turn = float(row["total_turnover"]) if row["total_turnover"] else 0.0
                close = float(row["close"])
                bars[oid][d] = dict(close=close, vwap=(turn / vol) if vol > 0 else close)
    cidx = {d: i for i, d in enumerate(cal_iso)}
    delta = D(0)
    in_lock = out_lock = 0
    for r in subs_list:
        code, mkt = r["symbol"].split(".")
        oid = f"{code}.{'XSHE' if mkt == 'SZ' else 'XSHG'}"
        d_t = r["opened"]
        if len(d_t) == 8:
            d_t = f"{d_t[:4]}-{d_t[4:6]}-{d_t[6:8]}"
        idx = cidx.get(d_t)
        d_t1 = cal_iso[idx + 1] if idx is not None and idx + 1 < len(cal_iso) else None
        bt1 = bars[oid].get(d_t1) if d_t1 else None
        bt = bars[oid].get(d_t)
        if bt1:
            px = D(str(bt1["vwap"]))
            in_lock += 1
        else:
            px = D(str(bt["close"])) if bt else (D(r["reference"]) / r["shares"])
            out_lock += 1
        delta += (-px * r["shares"]) - D(r["value"])
    return delta, in_lock, out_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()

    dest = args.workspace / "outputs" / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    tmp_root = Path.home() / "projects/ETFbacktest/.tmp_disk" / args.tag / "work"
    tmp_root.mkdir(parents=True, exist_ok=True)

    days_meta = load_69_days(ROOT / "backtest_review/history_1218/days.csv")
    cal_str = load_calendar_2026()
    cal_dates = [date.fromisoformat(f"{d[:4]}-{d[4:6]}-{d[6:8]}") for d in cal_str]
    cal_iso = [d.isoformat() for d in cal_dates]

    pcfs = build_pcfs([d for d, _ in days_meta], tmp_root)
    by_month = defaultdict(list)
    for d, part in days_meta:
        by_month[d[:6]].append((d, part))
    months = sorted(by_month)

    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = [pool.submit(run_month, m, by_month[m], pcfs, cal_dates, tmp_root, dest) for m in months]
        for fut in as_completed(futs):
            fut.result()

    all_days = {}
    for m in months:
        all_days.update(json.loads((dest / f"month_{m}.json").read_text()))

    # Aggregate totals & monthly table
    totals = {}
    monthly_pnl = {a: {} for a in ARMS}
    for arm in ARMS:
        rows = [all_days[d][arm]["daily"] for d, _ in days_meta]
        ends = [all_days[by_month[m][-1][0]][arm]["daily"] for m in months]
        subs_all = [x for m in months for x in all_days[by_month[m][-1][0]][arm]["subs_eod"]]
        pnl = sum(D(r["pnl"]) for r in rows)
        reprice = sum(D(r["reprice"]) for r in ends)
        t1_delta, in_lk, out_lk = compute_t1_vwap_delta(subs_all, cal_iso)
        for m in months:
            monthly_pnl[arm][m] = str(sum(D(all_days[d][arm]["daily"]["pnl"]) for d, _ in by_month[m]))
        totals[arm] = dict(
            rounds=sum(r["rounds"] for r in rows),
            cr=sum(r["cr"] for r in rows),
            discounts=sum(r["discounts"] for r in rows),
            premiums=sum(r["cr"] - r["discounts"] for r in rows),
            pnl=pnl,
            fees=sum(D(r["fees"]) for r in rows),
            reference_pnl=pnl + reprice,
            t1_vwap_pnl=pnl + t1_delta,
            t1_in_lock=in_lk,
            t1_out_lock=out_lk,
            worst_day=min(D(r["pnl"]) for r in rows),
            drawdown=max(D(r["drawdown"]) for r in rows),
            cash_peak=max(D(r["cash_peak"]) for r in rows),
            rejections=sum(r["rejections"] for r in rows),
            risk_batches=sum(r["risk_batches"] for r in rows),
            eod_etf_days=sum(r["etf"] != 0 for r in rows),
            gate_skip=sum(all_days[d][arm]["stats"].get("gate_skip", 0) for d, _ in days_meta),
            unconfirmed=sum(r["unconfirmed"] for r in ends),
        )

    cols = ["rounds", "cr", "discounts", "premiums", "pnl", "fees", "t1_vwap_pnl",
            "reference_pnl", "worst_day", "drawdown", "rejections", "risk_batches",
            "eod_etf_days", "gate_skip", "unconfirmed"]
    lines = [
        "# B1: 159915 69-Day Historical Benchmark (2026-03-19 to 2026-06-30)",
        "",
        "Sample role: `historical_benchmark_2026h1` (4 independent calendar months, 10M CNY/month, v2 ticks, <= 2026-06-30).",
        "",
        "| arm | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    for arm in ARMS:
        vals = [totals[arm][k] for k in cols]
        cells = [f"{v:,.2f}" if isinstance(v, D) else str(v) for v in vals]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "## Monthly P&L (CNY)", "", "| month | days | " + " | ".join(ARMS) + " |", "|---|---:|" + "---:|" * len(ARMS)]
    for m in months:
        lines.append(f"| {m} | {len(by_month[m])} | " + " | ".join(f"{D(monthly_pnl[a][m]):,.2f}" for a in ARMS) + " |")

    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    ph.save(dest, "summary", dict(tag=args.tag, role="historical_benchmark_2026h1",
                                  months={m: len(by_month[m]) for m in months},
                                  totals=totals, monthly_pnl=monthly_pnl))
    print("B1 COMPLETE", dest / "report.md", flush=True)


if __name__ == "__main__":
    main()
