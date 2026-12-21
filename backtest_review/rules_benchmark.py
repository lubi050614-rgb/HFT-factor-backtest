"""Capped July-August 159915 benchmark. Dispatch with python -m backtest_review.rules_benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
from datetime import date
from decimal import Decimal as D
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from backtest_review.exposure_gate import GateEntry
from backtest_review import account_run, direction_run as dr, nas_check, train_gate
from backtest_review import opportunity_run as op, phase_run as ph
from backtest_review.pilot_input import require
from arbbench.panel import CAL, ETF
from arbbench.protocol import RESULT, ROOT, record, sha
from hft_platform.arb import InstantArbStrategy, to_wind_code
from hft_platform.arb.settlement_rules import DailyStockBar, SingleMarketSubSettler


RICE = Path("/mnt/nas/data/riceQuant/whole_history")
WIDE = "fresh_gate2_wide_t1settle"
SETTLING = ("fresh_gate2_t1settle", WIDE)
ARMS = ("base", "fresh_gate2_legacy", *SETTLING)
RULES = SingleMarketSubSettler(target_normal_day=1, price_basis="vwap",
                               buy_fee_rate=D("0.00015"), refund_lag_days=0)


def training_days():
    days = sum(op.BLOCKS, ())
    require(len(op.BLOCKS) == 8 and all(op.BLOCKS) and len(days) == len(set(days)) == 32
            and all(d in train_gate.DAYS and "20260701" <= d <= "20260831" for d in days),
            "training calendar")
    return days


def pack(path):
    # Use the checked-in admission digest. No local copy of NAS reports is required.
    train_gate.pack(path)
    modules = ("train_budget", "exit_budget", "phase_run", "phase_stream", "phase_policy",
               "discount_probe", "pilot_input", "opportunity", "opportunity_run", "direction_run",
               "account_run", "exposure_gate", "rules_benchmark")
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as bundle:
        for module in modules:
            name = f"backtest_review/{module}.py"
            bundle.write(ROOT / name, name)
        for name in (account_run.PLAN, "backtest_review/budget_1217/manifest.json"):
            bundle.write(ROOT / name, name)


def _bar_rows(stream, days):
    """The annual file is date-first and chronological. Stop at the date prefix."""
    header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
    require(header[:2] == ["trade_date", "order_book_id"], "daily bar schema")
    previous = b""
    while prefix := stream.read(10):
        if prefix > b"2026-08-31":
            break
        require(previous <= prefix, "unsorted daily bars")
        previous = prefix
        rest = stream.readline()
        if prefix < b"2026-07-01" or prefix.decode() not in days:
            continue
        values = next(csv.reader([(prefix + rest).decode()]))
        yield dict(zip(header, values, strict=True))


def load_daily_bars(symbols: set[str], root: Path = RICE) -> dict[tuple[str, str], DailyStockBar]:
    days = {date.fromisoformat(d).isoformat() for d in training_days()}
    status = {}
    with (root / "trading_status/2026.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = row["trade_date"]
            if day not in days or row["market"] not in ("XSHE", "SZSE"):
                continue
            symbol = row["security_code"] + ".SZ"
            if symbol in symbols:
                require(row["suspended"] in ("0", "1"), "suspension flag")
                status[symbol, day] = row["suspended"] == "1"
    bars = {}
    with (root / "stock_bar_1d/2026.csv").open("rb") as f:
        for row in _bar_rows(f, days):
            symbol = to_wind_code(row["order_book_id"])
            if symbol not in symbols:
                continue
            day = row["trade_date"]
            key = symbol, day
            require(key in status and key not in bars, ("missing status or duplicate bar", key))
            volume = D(row["volume"] or 0)
            require(volume >= 0 and volume == int(volume), ("volume", key))
            # Bound VWAP scale so the frozen 28-digit Decimal ledger reconciles exactly.
            vwap = (D(row["total_turnover"]) / volume).quantize(D("1e-12")) if volume else D(0)
            prices = [D(row[field] or 0) for field in ("open", "high", "low", "close")]
            bars[key] = DailyStockBar(day, *prices, vwap, int(volume), status[key])
    for key, suspended in status.items():
        if suspended and key not in bars:
            bars[key] = DailyStockBar(key[1], D(0), D(0), D(0), D(0), D(0), 0, True)
    require(all((symbol, day) in bars for symbol in symbols for day in days),
            "incomplete 159915 bars or suspension flags")
    return bars


class WideFeed(account_run.Feed):
    """Only the stock purchase leg uses ten ticks. ETF and sales retain two."""

    def __init__(self, sessions, params):
        self.buyer = InstantArbStrategy(**dict(params, sweep_slippage_ticks=10))
        super().__init__(sessions, params)

    def _stock(self, ctx, component, book, buy):
        if buy:
            return self.buyer._stock(ctx, component, book, True)
        return super()._stock(ctx, component, book, False)


def replay(sessions, params, tape):
    standard = account_run.Feed([sessions[a] for a in ARMS if a != WIDE], params)
    wide = WideFeed([sessions[WIDE]], params)
    for arm, session in sessions.items():
        session.strategy.session = session
        session.strategy.feed = wide if arm == WIDE else standard

    def deliver(event):
        standard.deliver(event)
        wide.deliver(event)

    ph.phase_stream.run(list(sessions.values()), tape, deliver)


def run_day(base, day, accounts, prev, high, ref, calendar, bars):
    require(day in training_days() and set(accounts) == set(ARMS), "training day or arms")
    folder, pcf = op.inputs(base, day)
    require(pcf.etf_symbol == ETF and not pcf.is_cross_market_etf()
            and pcf.trade_date == date.fromisoformat(day).isoformat()
            and not (folder / "substitution_confirmations.json").exists(), "changed inputs")
    cfg = ph.panel_run.config(day)
    require(cfg.risk.max_unhedged_notional == 5_000_000
            and cfg.execution.equity_grid_ns == 10**9, "config")
    params = dict(cfg.strategy.params, min_premium_bps=1, min_discount_bps=1,
                  exit_mode="residual", rejection_retry_ns=5_000_000_000, sweep_slippage_ticks=2)
    due = ph._calendar(CAL, [date.fromisoformat(day)])
    # Attribution compares yesterday's marks with today's newly confirmed costs.
    before = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values())) - set(pcf.all_symbols())
    sessions = {}
    for arm in ARMS:
        p = accounts[arm]
        p.rollover_day()
        p.peak_cash_used = p.initial_cash - p.cash_available
        if arm in SETTLING:
            records = RULES.plan_confirmations(p, pcf.trade_date, calendar, bars)
            RULES.apply_confirmations(p, records)
        entry = GateEntry("base" if arm == "base" else "fresh_gate2", params)
        s = account_run.Session(
            [], pcf, p, ph.CreationRedemptionEngine(settlement_date=due), entry,
            ph.FeeSchedule(), ph.ArbRiskGuard(cfg.risk), etf_mode="l3_fifo",
            equity_grid_ns=cfg.execution.equity_grid_ns,
        )
        require(s.entry_latency_ns == 2_000_000, "latency")
        sessions[arm] = s
    replay(sessions, params, ph.phase_stream.stream(folder, pcf, extra))

    data = {}
    for arm, s in sessions.items():
        st, p = s.strategy, s.portfolio
        require(not st.paused, "timer outstanding")
        now = ph.account(s, before[arm], prev[arm])
        daily = now["daily"]
        prev[arm] = daily["equity"]
        orders_sha = s.messages.hexdigest()
        fills_sha = hashlib.sha256(repr(s.trades_log).encode()).hexdigest()
        if arm == "base":
            require(json.loads(json.dumps(daily, default=str)) == ref["daily"], (day, "base daily"))
            require(orders_sha == ref["orders_sha"] and fills_sha == ref["fills_sha"],
                    (day, "base execution"))
        stats = st.stats
        require(stats["wait"] == stats["sent"] + stats["invalid"] + stats["declined"]
                + stats["gate_skip"] and (not st.timed or stats["sent"] == daily["rounds"]),
                "wake accounting")
        require(all(x["send"] - x["trigger"] == account_run.WAIT * st.timed
                    for x in st.links.values()), "opening clock")
        draw = D(0)
        for sample in s.equity_curve:
            high[arm] = max(high[arm], sample["equity"])
            draw = max(draw, high[arm] - sample["equity"])
        pending = [i for i in p.pending_settlements if not i.settled
                   and i.announced_amount is None and i.kind == "CREATE_CASH_SUB"]
        daily.update(
            premiums=daily["rounds"] - daily["discounts"], drawdown=draw,
            sub_settled_count=sum(r.kind == "CREATE_CASH_SUB" for r in s.settlements_log),
            sub_unconfirmed_eod=len(pending),
            total_sub_deposit_frozen=sum((e.sub_deposit_frozen for e in s.cr_events_log
                                          if e.status == "ACCEPTED"), D(0)),
            reprice=sum((i.signed_value() - i.signed_value(p.last_marks) for i in pending), D(0)),
        )
        data[arm] = dict(daily=daily, trades=now["trades"], stats=stats,
                         orders_sha=orders_sha, fills_sha=fills_sha)
        st.session = st.feed = None
    return data


def block(base, days, dest, bars):
    allowed = training_days()
    require(tuple(days) in op.BLOCKS and all(d in allowed for d in days), "training block")
    dates = [date.fromisoformat(day) for day in days]
    due = ph._calendar(CAL, dates)
    require(all(due(d, 1) == n for d, n in zip(dates, dates[1:])), "discontinuous block")
    original = dest.parent / dr.SOURCE / "summary.json"
    require(sha(original) == dr.EXPECTED, "baseline receipt")
    refs = json.loads(original.read_text())["days"]
    accounts = {arm: ph.MultiAssetPortfolio(op.CAPITAL) for arm in ARMS}
    prev = dict.fromkeys(ARMS, D(op.CAPITAL))
    high = prev.copy()
    result = {}
    for day in days:
        result[day] = run_day(base, day, accounts, prev, high, refs[day]["arms"]["base"], dates, bars)
        print(day, [r["daily"]["rounds"] for r in result[day].values()], flush=True)
    ph.finish_block(result, accounts)
    for day, rows in result.items():
        for row in rows.values():
            del row["trades"]
        ph.save(dest, day, rows)


def totals(data):
    days = training_days()
    require(set(data) == set(days) and all(set(data[d]) == set(ARMS) for d in days), "coverage")
    result = {}
    for arm in ARMS:
        rows = [data[d][arm]["daily"] for d in days]
        ends = [data[b[-1]][arm]["daily"] for b in op.BLOCKS]
        pnl = sum(D(r["pnl"]) for r in rows)
        result[arm] = dict(
            rounds=sum(r["rounds"] for r in rows), cr=sum(r["cr"] for r in rows),
            discounts=sum(r["discounts"] for r in rows), premiums=sum(r["premiums"] for r in rows),
            pnl=pnl, fees=sum(D(r["fees"]) for r in rows),
            reference_pnl=pnl + sum(D(r["reprice"]) for r in ends),
            worst_day=min(D(r["pnl"]) for r in rows), drawdown=max(D(r["drawdown"]) for r in rows),
            cash_peak=max(D(r["cash_peak"]) for r in rows),
            rejections=sum(r["rejections"] for r in rows),
            risk_batches=sum(r["risk_batches"] for r in rows),
            eod_etf_days=sum(r["etf"] != 0 for r in rows),
            sub_settled_count=sum(r["sub_settled_count"] for r in rows),
            sub_unconfirmed_eod=sum(r["sub_unconfirmed_eod"] for r in ends),
            total_sub_deposit_frozen=sum(D(r["total_sub_deposit_frozen"]) for r in rows),
        )
    return result


def report(summary):
    lines = [
        "# 159915 cash substitution benchmark", "",
        f"32 July–August 2026 sessions in 8 independent blocks. Base daily results, orders "
        f"and fills match `{dr.SOURCE}` on every date.",
        "",
        "Fresh entries reprice after 1 ms with a 2% exposure buffer. The two settlement arms "
        "use next-normal-day VWAP plus 1.5 bp, confirmed at the following open and paid at "
        "that close. Only wide stock purchases sweep 10 ticks. Other sweeps use 2 ticks.",
        "",
        "Amounts are CNY. Buy-back fees enter substitution costs. Fees show trading charges. "
        "Reference P&L reprices open claims at block ends. Drawdown is within blocks. "
        "Unconfirmed counts sum block-end claims. Deposits sum new freezes on accepted creations.",
        "",
        "| Metric | " + " | ".join(ARMS) + " |",
        "|---|" + "---:|" * len(ARMS),
    ]
    for metric in summary["base"]:
        values = [summary[arm][metric] for arm in ARMS]
        cells = [f"{v:,.2f}" if isinstance(v, D) else str(v) for v in values]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def remote(tag, workspace):
    days = training_days()
    base, dest = train_gate.start(tag, "rules", workspace)
    gate = workspace / "outputs" / ph.SOURCE / "summary.json"
    manifest = json.loads((ph.SUITE / "budget_1217/manifest.json").read_text())
    require(sha(gate) == manifest["summaries"][ph.SOURCE], "admission digest")
    admission = ph.verify_gate(gate)
    require(admission["metadata"] == train_gate.metadata(base), "metadata")
    require(set(days) == {d for d, entry in admission["days"].items()
                          if entry["status"] == "verified"}, "admission set")
    files = [*sorted((ph.BT / "src/hft_platform/arb").glob("*.py")),
             ph.BT / "configs/runs/arb_159915.yaml", *sorted(ph.SUITE.glob("*.py")),
             *sorted((ROOT / "arbbench").glob("*.py"))]
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    meta = dict(run_id=tag, code=code, source=dr.SOURCE, digest=dr.EXPECTED,
                protocol=sha(ROOT / account_run.PLAN), arms=ARMS, blocks=op.BLOCKS,
                wait=account_run.WAIT, settlement={k: str(v) if isinstance(v, D) else v
                                                    for k, v in vars(RULES).items()},
                stock_buy_ticks={arm: 10 if arm == WIDE else 2 for arm in ARMS})
    record("rules", "panel", days, **meta)
    (dest / "access.jsonl").write_bytes((RESULT / "access.jsonl").read_bytes())
    symbols = {c.symbol for day in days for c in op.read_pcf(day).components if c.shares}
    require(symbols and all(s.endswith(".SZ") for s in symbols), "single-market components")
    bars = load_daily_bars(symbols)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block, base, b, dest, bars) for b in sorted(op.BLOCKS, key=len, reverse=True)]
        for job in as_completed(jobs):
            job.result()
    data = {d: json.loads((dest / (d + ".json")).read_text()) for d in sorted(days)}
    summary = totals(data)
    ph.save(dest, "summary", dict(**meta, days=data, totals=summary))
    (dest / "report.md").write_text(report(summary), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    if args.remote:
        if args.workspace is None:
            parser.error("--remote requires --workspace")
        remote(args.remote, args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv", None, "rules", "rules_benchmark", pack))
