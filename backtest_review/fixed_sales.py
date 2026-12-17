"""Counterfactual ETF sales at frozen creation confirmations, never open new rounds."""
import argparse
from decimal import Decimal as D
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

from arbbench.protocol import ROOT, RESULT, guard, record, sha
from backtest_review import crossday, nas_check

POLICIES = ("once", "retry", "half_wait", "gated_post")
DAYS = ("20260615", "20260909", "20260910", "20260911")
SOURCE_DAYS = ("20260615","20260616","20260617","20260909","20260910","20260911","20260914")


def pack(path, source):
    if not re.fullmatch("cross_[0-9a-f]{12}", source):
        raise ValueError("Expected a crossday run ID")
    record("freeze_creation_tasks", "panel", SOURCE_DAYS, source=source)
    folder = ROOT/"outputs"/source
    crossday.verify(folder, source)
    crossday.pack(path)
    with ZipFile(path, "a") as z:
        z.write(Path(__file__), "backtest_review/fixed_sales.py")
        z.writestr("source.json", json.dumps(dict(source=source, digest=sha(folder/"summary.json"))))


def simulate(events, tasks, policy, *, reproduce=False, prints_only=False):
    """Hold the confirmation schedule fixed. Use the account's exchange matcher and clocks."""
    from bisect import bisect_right
    from hft_platform.arb.matcher import HybridMatcher, LiveOrder
    from arbbench.panel import ETF
    from taskbench.split import SIZE, MS
    books = [e for e in events if e.kind == "l3_book"]
    stamps = [e.local_ts for e in books]

    def at(ts):
        # CR confirmations precede same-time local deliveries.
        index = bisect_right(stamps, ts-1)-1
        if index < 0 or not books[index].payload.valid:
            raise ValueError("Missing local valuation")
        return books[index].payload

    class PrintsOnly(HybridMatcher):
        def _sweep(self, order, ts, maker=False):
            return [] if maker else super()._sweep(order, ts, maker)

    matcher = (PrintsOnly if prints_only else HybridMatcher)(ETF, "l3_fifo")
    rows, agenda, owners = [], [], {}
    for i, task in enumerate(tasks):
        start = task["start"]
        book = at(start)
        split = book.bids[0][1] > book.asks[0][1]
        if (book.best_ask != D(task["ask"]) or book.best_bid-D(".002") != D(task["limit"])
                or split != task["post"]):
            raise ValueError(("Creation book drift", task["key"]))
        half = policy == "half_wait" or policy == "gated_post" and split
        rows.append(dict(arb_id=task["key"], policy=policy, start=start,
                         limit=task["limit"], ask=task["ask"], bid_qty=book.bids[0][1],
                         ask_qty=book.asks[0][1], end_mid=at(start+6000*MS).mid_price,
                         left=SIZE, first_qty=0, post_qty=0, mid_qty=0, last_qty=0,
                         value=D(0), fees=D(0), rejected=0, half=half, reports=0,
                         post_by_print=0, post_by_book=0))
        steps = [(2,"first")]
        if policy == "gated_post" and half:
            steps.extend([(6,"post"), (1002,"cancel")])
        if policy != "once":
            steps.extend([(1006,"mid"), (5902,"last")])
        for offset, stage in steps:
            agenda.append((start+offset*MS, i, stage))

    def apply(fills, kind=None):
        for f in fills:
            i, stage = owners[f.order_id]
            row = rows[i]
            row["reports"] += 1
            row[stage+"_qty"] += f.qty
            if stage == "post":
                row["post_by_print" if kind == "l3_raw" else "post_by_book"] += f.qty
            row["left"] -= f.qty
            row["value"] += f.qty*f.price
            if row["left"] < 0 or f.ts+2*MS > row["start"]+6000*MS:
                raise ArithmeticError("Overfill or late report")

    cursor = 0
    for oid, (ts, i, stage) in enumerate(sorted(agenda), 1):
        while cursor < len(events) and events[cursor].exch_ts <= ts:
            apply(matcher.on_market_exchange(events[cursor]), events[cursor].kind)
            cursor += 1
        row = rows[i]
        if stage == "cancel":
            for old in list(matcher.working):
                if owners[old] == (i, "post"):
                    matcher.on_cancel_arrival(old, ts)
            continue
        if not row["left"]:
            continue
        if any(owners[k][0] == i for k in matcher.working):
            raise ArithmeticError("Overlapping children")
        if reproduce:
            child = tasks[i]["children"][stage]
            if child["send"] != ts-2*MS:
                raise ArithmeticError("Submission timing")
            if child["status"] == "REJECTED" and child["terminal"] == child["send"]:
                row["rejected"] += 1
                continue
        qty = SIZE//2 if stage == "first" and row["half"] else row["left"]
        post = stage == "post"
        owners[oid] = (i,stage)
        order = LiveOrder(oid, ETF, True, "SELL", D(row["ask" if post else "limit"]),
                          qty, tif="GTX" if post else "IOC")
        status, fills = matcher.on_order_arrival(order, ts)
        row["rejected"] += int(status == "REJECTED")
        apply(fills)
    if matcher.working:
        raise ArithmeticError("Open orders")
    for row in rows:
        row["fees"] = row["value"]*D(".00006")
        row["marked"] = row["value"]-row["fees"]+row["left"]*row["end_mid"]
    return rows


def first_task_check(folder, row):
    """Audit the first counterexample against the separate single-asset engine."""
    import numpy as np
    import polars as pl
    from taskbench import split as s
    tables = []
    for name, fields in (("order",s.ORDER), ("trade",s.TRADE)):
        df = pl.read_parquet(folder/f"etf_{name}.parquet").select(
            pl.col("ts").dt.timestamp("ns"), *fields)
        tables.append({c:df[c].to_numpy() for c in df.columns})
    tape = s.fe._encode(*tables, np.empty((0,2),np.int64))
    s.check_day(tape, "20260615")
    start = row["start"]
    frame = pl.DataFrame([dict(decision_ns=start, limit_raw=int(D(row["limit"])*10000),
                               ask_raw=int(D(row["ask"])*10000), bid_qty=row["bid_qty"],
                               ask_qty=row["ask_qty"])])
    check = s.replay(tape, frame, "gated_post").to_dicts()[0]
    check["account_post_qty"] = row["post_qty"]
    check["account_value"] = row["value"]
    check["invalid_local_ms"] = ((tape.ts[(tape.feed_flags < 0) & (tape.ts >= start)
        & (tape.ts < start+s.NS)] + s.FEED - start)/s.MS).tolist()
    return check


def run_day(day, window, base):
    from hft_platform.arb.feed import _l3_histories, _l3_events
    from arbbench.panel import STORE, ETF
    guard("panel", [day])
    folder = STORE/"p0_1"/ETF/day
    for name in ("etf_order.parquet","etf_trade.parquet"):
        crossday.copy_input(base, folder/name, window["inputs"][day][name])
    history = _l3_histories(folder, ETF, {ETF}, day)[ETF]
    events = list(_l3_events(history, ETF, lambda *_:1_000_000, True, True, [], None))
    del history
    details = window["diagnostics"][day]["factor"]
    tasks = sorted(details["sales"].values(), key=lambda t:t["start"])
    actual = simulate(events, tasks, "gated_post", reproduce=True)
    for task, row in zip(tasks, actual, strict=True):
        expected = sum(D(f["value"]) for f in details["etf_fills"]
                       if f["tag"].startswith(task["key"]+":"))
        if (row["left"] != task["deadline_left"] or row["value"] != expected or
                any(row[k+"_qty"] != c["filled"] for k,c in task["children"].items())):
            raise ArithmeticError(("Account mismatch", day, task["key"], row, expected))
    print(day, len(tasks), "account sales matched", flush=True)
    rows = [dict(row, day=day) for p in POLICIES for row in simulate(events, tasks, p)]
    conservative = simulate(events, tasks, "gated_post", prints_only=True)
    for row, only in zip((r for r in rows if r["policy"] == "gated_post"), conservative, strict=True):
        row.update(prints_only_post=only["post_qty"], prints_only_marked=only["marked"],
                   prints_only_left=only["left"])
    del events
    if day == "20260615":
        only = conservative[0]
        check = first_task_check(folder, actual[0])
        check.update(account_print=actual[0]["post_by_print"], account_book=actual[0]["post_by_book"],
                     prints_only_post=only["post_qty"], prints_only_value=only["value"])
        return rows, check
    return rows, None


def remote(tag, workspace):
    base = Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"fixed_[0-9a-f]{12}", tag) or ROOT != base/tag
            or not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("Invalid dispatch")
    crossday.merge_locks(base)
    meta = json.loads((ROOT/"source.json").read_text())
    source = meta["source"]
    record("fixed_sales", "panel", SOURCE_DAYS, source=source, run_id=tag, policies=POLICIES,
           tape_days=DAYS)
    path = workspace/"outputs"/source/"summary.json"
    if sha(path) != meta["digest"]:
        raise ValueError("Crossday output changed")
    out = workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    data = json.loads(path.read_text())
    rows = []
    for w, window in data["windows"].items():
        for day, diag in window["diagnostics"].items():
            if diag["factor"]["sales"]:
                if day not in DAYS:
                    raise ValueError("Unexpected creation date")
                decisions, check = run_day(day, window, base/source)
                rows.extend(decisions)
                if check is not None:
                    meta["engine_check"] = check
                    print("first task", check, flush=True)
    (out/"summary.json").write_text(json.dumps(dict(meta, run_id=tag, rows=rows), indent=2, default=str))
    (out/"report.md").write_text(f"# Fixed sales\n\n{len(rows)} decisions verified.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, args.workspace)
    elif args.source:
        nas_check.dispatch_job("etf-srv", None, "fixed", "fixed_sales", lambda p:pack(p, args.source))
    else:
        parser.error("supply --source cross_<id>")
