"""Small, date-locked PCF audit and optional legacy first-window census."""

import argparse
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
import json

import pyarrow.parquet as pq

from hft_platform.arb.pcf import load_pcf, to_rq_code
from hft_platform.arb.research import check_dates, trailing_dc


def history(rows):
    result = []
    published = {row["trade_date"]: row for row in rows}
    if len(published) != len(rows):
        raise ValueError("Duplicate PCF publication")
    for day, row in sorted(published.items()):
        if row["date"] != day:
            raise ValueError("Wrong publication date")
        prev = published.get(row["pre_date"])
        if not prev or row["unit_subscribe_redeem"] != prev["unit_subscribe_redeem"]:
            continue
        raw = row["cash_component"], prev["est_cash_component"], prev["nav_per_basket"]
        if None in raw:
            continue
        actual, estimate, base = map(lambda x: D(str(x)), raw)
        if all(x.is_finite() for x in (actual, estimate, base)) and base > 0:
            result.append(dict(trade_date=row["pre_date"], published=day,
                               dc_bp=str((actual - estimate) * 10000 / base)))
    return result[-20:]


def audit(root, day, symbols, stage="train"):
    check_dates([day], stage)
    cash = root / "etf_cash_components_2026.parquet"
    stocks = root / "etf_components_2026.parquet"
    rows = pq.read_table(cash, filters=[("trade_date", ">=", "2026-07-01"),
                                       ("trade_date", "<=", day),
                                       ("order_book_id", "in", list(map(to_rq_code, symbols)))],
                         pre_buffer=False).to_pylist()
    result = {}
    for symbol in symbols:
        pcf = load_pcf(symbol, day, cash, stocks)
        hist = history([row for row in rows if row["order_book_id"] == to_rq_code(symbol)])
        trail = trailing_dc(hist, day)
        nav = pcf.nav_per_basket
        if not nav.is_finite() or nav <= 0:
            raise ValueError("Invalid NAV")
        result[symbol] = dict(unit=pcf.unit_shares, nav=nav, components=len(pcf.components),
                              remote=sum(c.is_cross_market for c in pcf.components),
                              history_n=len(hist), trail_bp=trail, history_pass=trail is not None and trail < 5,
                              first_net20_pass=nav <= 2_000_000, history=hist)
    return result


def census(root, day):
    check_dates([day], "train")
    path = root / "eps" / ("ep_" + day.replace("-", "") + ".parquet")
    counts = Counter()
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(8192, columns=["sig", "dir", "efill", "room"], use_threads=False):
            for r in batch.to_pylist():
                if r["sig"] not in (22, 23):
                    continue
                key = str(r["sig"]) + ("_create" if r["dir"] == 0 else "_redeem")
                counts[key + "_windows"] += 1
                counts[key + "_legacy_first_leg_removed"] += int(not (r["room"] > 0 and r["efill"]))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", default="2026-08-03")
    parser.add_argument("--stage", choices=("train", "benchmark"), default="train")
    parser.add_argument("--pcf", type=Path)
    parser.add_argument("--cells", type=Path)
    parser.add_argument("--symbols", nargs="+", default=["159915.SZ", "159919.SZ", "512200.SH"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.pcf or args.cells):
        parser.error("Expected --pcf or --cells")
    check_dates([args.day], args.stage)
    report = {"day": args.day, "stage": args.stage, "account": 10000000, "net_max": 0.2}
    if args.pcf:
        report["pcf"] = audit(args.pcf, args.day, args.symbols, args.stage)
    if args.cells:
        report["legacy_diagnostic_only"] = census(args.cells, args.day)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, default=str)[:350])
