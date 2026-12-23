"""Reconcile raw prints to FIFO books and summarize the two 512200 runs."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from datetime import datetime
from decimal import Decimal as D
from hashlib import file_digest
import json
from pathlib import Path
import shutil

import pyarrow.parquet as pq

from hft_platform.arb.feed import _continuous, _l3_histories, _l3_events, _rows
from hft_platform.arb.research import CST, NS
from hft_platform.arb.matcher import HybridMatcher
from prepare_arb_basket import _extract
from research_0803 import FOLDER, NAS, RAW, DAY, ETF, dump

START = int(datetime.fromisoformat(DAY + "T09:30:00+08:00").timestamp()) * NS
PM = START + 12600 * NS
CLOSE = PM + 7020 * NS


def prints():
    counts, shares = Counter(), Counter()
    for prefix in ("stock", "etf"):
        for ts, row in _rows(FOLDER / f"{prefix}_trade.parquet", ("trade_code", "volume")):
            if ts >= CLOSE:
                continue
            symbol = ETF if prefix == "etf" else row["wind_code"]
            if symbol.endswith(".SH") or row["trade_code"] == "0":
                counts[symbol] += 1
                shares[symbol] += row["volume"]
    return counts, shares


def snapshots(symbol, folder=FOLDER):
    def read(path, fields):
        for ts, row in _rows(path, fields):
            if row["wind_code"][:6] == symbol[:6]:
                yield ts, row
    history = _l3_histories(folder, ETF, {symbol}, DAY, read)[symbol]
    times, bbo = [], []
    for e in _l3_events(history, symbol, lambda *_: 0, True, True, [], None):
        if e.kind == "l3_book":
            times.append(e.exch_ts)
            bbo.append((int(e.payload.best_bid * 10000), int(e.payload.best_ask * 10000)))
    total = exact = nearby = 0
    for ts, row in read(folder / "basket_quotes.parquet", ("bid_price_1", "ask_price_1")):
        expect = row["bid_price_1"], row["ask_price_1"]
        if not _continuous(ts) or not all(expect):
            continue
        total += 1
        lo = max(START if ts < PM else PM, ts - 3*NS)
        hi = min((START + 7200*NS if ts < PM else CLOSE) - 1, ts + 3*NS)
        j = bisect_right(times, ts) - 1
        exact += int(j >= 0 and bbo[j] == expect)
        nearby += int(expect in bbo[max(0, bisect_right(times, lo)-1):bisect_right(times, hi)])
    return dict(two_sided=total, asof=exact, within_3s=nearby)


def sse_control():
    code = "600000.SH"
    folder = Path(".tmp_disk/control600000")
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("order", "trade", "quote"):
        name = "basket_quotes" if kind == "quote" else "stock_" + kind
        _extract(RAW / f"{kind}.parquet", folder / f"{name}.parquet", {code})
    result = snapshots(code, folder)
    history = _l3_histories(folder, ETF, {code}, DAY)[code]
    matcher = HybridMatcher(ETF, "l3_fifo", l3_symbols={code})
    for event in _l3_events(history, code, lambda *_: 0, True, True, [], None):
        matcher.on_market_exchange(event)
    stats = matcher.histories[code].stats
    raw = [r["volume"] for t, r in _rows(folder / "stock_trade.parquet", ("volume",)) if t < CLOSE]
    result.update(source_prints=len(raw), source_qty=sum(raw),
                  fifo_prints=stats["trade_count"], fifo_qty=stats["trade_qty"])
    return result


def timestamp(st):
    # tick_arb.grid_ns runs 09:30:00.100 through 11:29:59.900 inclusive.
    am = 143997
    return (START if st < am else PM) + 100000000 + (st % am) * 50000000


def check_preliminary(events):
    # Independent raw SSE file. Check each preliminary deposit against the
    # per-stock PCF, without inventing an aggregate line or a broker receipt.
    source = NAS / "data/etf_pcf/releases/20260803/20260803_SH_COMPONENT_RAW.parquet"
    rows = pq.read_table(source, filters=[("FundInstrumentID", "=", ETF),
                                         ("TradingDay", "=", 20260803)]).to_pylist()
    remote = {r["InstrumentID"]: r for r in rows if r["UnderlyingSecurityID"] == "102"}
    if len(remote) != 33:
        raise ValueError("Unexpected cross-market PCF constituents")
    checks = []
    for event in events:
        if event["status"] != "ACCEPTED" or event["direction"] != "CREATE":
            continue
        subs = json.loads(event["cash_substitutions"])
        reference = deposit = D(0)
        mismatches = []
        for code, r in remote.items():
            expected = D(str(r["SubstitutionCashAmount"]))
            frozen = expected * (1 + D(str(r["CreationPremiumRate"])))
            reference += expected
            deposit += frozen
            actual = subs.get(code, {})
            if (actual.get("shares") != r["Quantity"] or D(actual["reference_amount"]) != expected
                    or D(actual["frozen_amount"]) != frozen):
                mismatches.append(code)
        checks.append(dict(components=len(remote), reference=reference, expected_deposit=deposit,
                           engine_deposit=event["remote_preliminary"], mismatches=mismatches,
                           local_subs=sorted(set(subs) - set(remote)),
                           ratio_amount=event["cash_ratio_amount"], ratio_base=event["cash_ratio_base"]))
    return checks


def compare(folder, old):
    doc = json.loads((folder / "summary.json").read_text())
    def read(name):
        return pq.read_table(folder / (name + ".parquet")).to_pylist()
    rounds, trades, orders, events = map(read, ("round_trips", "trades", "orders", "cr_events"))
    if abs(sum((x["net_pnl"] for x in rounds), D(0)) - D(str(doc["net_pnl"]))) > D(".000001"):
        raise ValueError("Round totals do not reconcile")
    if len(trades) != doc["trades"] or not doc["reconciliation_passed"]:
        raise ValueError("Trade count or cash reconciliation failed")
    diag = doc["daily"][0]["research"]
    windows = {(x["ts"], x["direction"]) for x in diag["candidates"]}
    paired = [(x, (timestamp(x["st"]), "CREATE" if not x["dir"] else "REDEEM") in windows)
              for x in old if x["sig"] == diag["threshold_bp"] // 5 + 21]
    keys = ("run_name", "config_hash", "orders", "trades", "creates", "redeems", "cr_rejected", "rounds",
            "initial_equity", "final_equity", "net_pnl", "fees_and_tax", "max_drawdown", "peak_cash_used",
            "residual_positions", "funding_shortfall", "peak_shortfall", "pending_settlements",
            "unconfirmed_substitutions", "reconciliation_diff", "research_checks_passed", "settlement_source")
    result = {k: doc[k] for k in keys}
    result.update(counts=diag["counts"], old_windows=paired, new_windows=len(windows),
                  candidates=diag["candidates"][:20], rounds_detail=rounds[:20],
                  preliminary_checks=check_preliminary(events),
                  trade_timeline=[dict(exchange_ns=t["exchange_ts"], symbol=t["symbol"], side=t["side"],
                                       qty=t["qty"], price=t["price"]) for t in trades[:100]],
                  order_rejections=Counter(o["reason"] for o in orders if o["status"] == "REJECTED"),
                  trade_qty=Counter(), cr_terms=Counter(e["terms_status"] for e in events),
                  cr_reasons=Counter(e["reason"] for e in events if e["status"] != "ACCEPTED"),
                  modeled=Counter(x["reason"] for x in doc.get("modeled_confirmations", [])),
                  daily=[{k: d[k] for k in ("trade_date", "net_pnl", "available_cash", "settlements")}
                         for d in doc["daily"]])
    for trade in trades:
        result["trade_qty"][trade["side"] + ("_etf" if trade["symbol"] == ETF else "_stocks")] += trade["qty"]
    return result, doc["daily"][0]["coverage"]


def audit(full, hybrid, target, pilot):
    target.mkdir(parents=True, exist_ok=False)
    old = pq.read_table(NAS / "experiments/20261219_arb_cells/out/eps/ep_20260803.parquet",
                        filters=[("fund_code", "=", ETF), ("sig", "in", [22, 23])],
                        columns=["sig", "dir", "st", "xnet0", "imp", "efill", "bp1"]).to_pylist()
    result = dict(day=DAY, symbol=ETF, control=json.loads((pilot / "report.md").read_text()),
                  census=json.loads((pilot / "summary.json").read_text()), legacy=old)
    for label, path in (("hybrid", hybrid), ("full", full)):
        result[label], coverage = compare(path, old)
        shutil.copytree(path, target / label)
    if len(coverage) != 70 or any(i["actual"] != "l3_fifo" for i in coverage.values()):
        raise ValueError("Expected the ETF and all 69 stocks on FIFO")
    inputs_dir = target / "inputs"
    inputs_dir.mkdir()
    for name in ("rv_full.yaml", "rv_hybrid.yaml"):
        shutil.copyfile(Path("configs") / name, inputs_dir / name)
    for p in FOLDER.parent.glob("2026080[345]/*.json"):
        shutil.copyfile(p, inputs_dir / (p.parent.name + "_" + p.name))
    for name in ("research_0803.py", "audit_research_0803.py", "prepare_research_day.py"):
        shutil.copyfile(Path("tools") / name, inputs_dir / name)
    counts, shares = prints()
    bad = {}
    for s, info in coverage.items():
        tape = info["tape"]
        actual = tape.get("trade_count", 0), tape.get("trade_qty", 0)
        if actual != (counts[s], shares[s]):
            bad[s] = [counts[s], shares[s], *actual]
    if set(counts) != set(coverage):
        raise ValueError("Raw symbol set does not match account")
    result["tape"] = dict(symbols=len(coverage), prints=sum(counts.values()), qty=sum(shares.values()),
                          etf_prints=counts[ETF], etf_qty=shares[ETF], mismatches=bad,
                          bursts=sum(i["bursts"] for i in coverage.values()),
                          updates=sum(i["updates"] for i in coverage.values()))
    result["bbo"] = {s: snapshots(s) for s in (ETF, "600048.SH", "000002.SZ")}
    result["sse_control"] = sse_control()
    inputs = json.loads((FOLDER / "research.json").read_text())
    result["lag"] = {k: inputs[k] for k in ("index", "lag_ns", "fit_through", "lag_mse")}
    result["sha256"] = {}
    for path in sorted(target.glob("*/*")):
        if path.is_file():
            with path.open("rb") as stream:
                result["sha256"][str(path.relative_to(target))] = file_digest(stream, "sha256").hexdigest()
    dump(target / "summary.json", result)
    lines = ["# 512200.SH 2026-08-03", "", "Feed | Orders | Fills | Creates | Redeems | Model PnL (CNY) | Checks",
             "---|---:|---:|---:|---:|---:|---"]
    for label in ("full", "hybrid"):
        r = result[label]
        lines.append(f"{label} | {r['orders']} | {r['trades']} | {r['creates']} | {r['redeems']} | "
                     f"{r['net_pnl']:.4f} | {r['research_checks_passed']}")
    lines.extend(["", "Real historical orders and prints. Manager execution and settlement are simulated.",
                  "", str(result["tape"]), "", str(result["bbo"])])
    (target / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = ArgumentParser()
    for arg in ("full", "hybrid", "target", "pilot"):
        parser.add_argument("--" + arg, type=Path, required=True)
    audit(**vars(parser.parse_args()))
