"""Check every fill against Python and time cached SZSE FIFO backtests."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path
from statistics import median
from time import perf_counter

from run_mm_v2_eval import (
    CASH,
    EXECUTION,
    TIGHT,
    VARIANTS,
    run_day,
    train_selection,
    verified_dates,
)

from hft_platform.arr_mc import SymmetricMM, _AlignedSession, order_qty
from hft_platform.data import load_day
from hft_platform.fast_engine import load_fast_day, prepare_fast_day, run_fast_day
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import read

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data/etf_split"
CACHE = ROOT / ".cache/fast_days"
DAY = "20260901"
FIELDS = [
    "ts",
    "exchange_ts",
    "order_id",
    "side",
    "qty",
    "price",
    "fee",
    "source_order_id",
    "source_trade_id",
    "ahead_before",
]


def settings():
    rule = dict(
        read(ROOT / "configs/rules/instruments.yaml")[0], t_plus=0, minimum=0, commission=0.00006
    )
    return rule, read(ROOT / "configs/risk/default.yaml")


def single(symbol, *, warmup=False):
    t = perf_counter()
    path = prepare_fast_day(SPLIT, symbol, DAY, CACHE)
    prep = perf_counter() - t
    day = load_fast_day(path)
    print(f"{symbol} rows={len(day.ts)} prepare/check={prep:.4f}s", flush=True)
    if warmup:
        t = perf_counter()
        run_fast_day(day, aligned_timer=True)
        print(
            f"JIT first replay (includes dispatch/cache load) {perf_counter() - t:.4f}s", flush=True
        )
    folder = SPLIT / symbol / DAY
    cfg = {
        "instrument": symbol,
        "exchange": "SZSE",
        "raw_path_template": str(folder),
        "feed_latency_ns": 10**6,
        "cache_dir": str(ROOT / ".cache/l3_universe_days"),
        "price_special_orders": True,
    }
    t = perf_counter()
    _, stats = load_day(cfg, folder, DAY, fifo=True)
    history = stats.pop("_fifo")[0]
    events = build_l3_market_events(history, price_special_orders=True)
    feed_s = perf_counter() - t
    depth = next(e.value for e in events if e.kind == "quote")
    qty = order_qty((depth[0][0][0] + depth[1][0][0]) / 2)
    base = 5 * qty
    rule, risk = settings()
    risk["max_position"] = max(risk["max_position"], 2 * base + 1)
    for name in ("v1_as_ofi", "v2_l5", "baseline_sym"):
        st = (
            SymmetricMM(qty, base, base, 0, 0.001)
            if name == "baseline_sym"
            else ASOFIMM(qty, base, base, **TIGHT, **VARIANTS[name])
        )
        p = Portfolio(CASH)
        p.inventory["BUY", "YD"] = base
        t = perf_counter()
        session = _AlignedSession(
            events, p, st, rule, dict(EXECUTION, price_special_orders=True), risk, history=history
        ).run()
        python_s = perf_counter() - t
        t = perf_counter()
        day = load_fast_day(prepare_fast_day(SPLIT, symbol, DAY, CACHE))
        loaded = perf_counter()
        timings = {}
        result = run_fast_day(day, name, aligned_timer=True, timings=timings)
        finished = perf_counter()
        pnl = float(p.cash - CASH + (p.position - base) * Decimal(str(session.mark)))
        assert result["fills"] == len(session.trades), (
            symbol,
            name,
            result["fills"],
            len(session.trades),
        )
        for i, (a, b) in enumerate(zip(result["trades"], session.trades)):
            for k in FIELDS:
                assert a[k] == b[k], (symbol, name, i, k, a[k], b[k])
        assert abs(result["net_pnl"] - pnl) < 1e-5, (symbol, name, result["net_pnl"], pnl)
        for k in (
            "quotes_sent",
            "ofi_cancels",
            "tfi_cancels",
            "l5_cancels",
            "age_cancels",
            "skew_cancels",
        ):
            expected = len(session.orders) if k == "quotes_sent" else getattr(st, k, 0)
            assert result[k] == expected, (symbol, name, k, result[k], expected)
        kernel, total = timings["kernel_s"], finished - t
        print(
            f"C9 {symbol} {name} fills={result['fills']} pnl={pnl:.8f} "
            f"python_load_feed={feed_s:.4f} python_session={python_s:.4f} "
            f"kernel={kernel:.4f} in_memory={finished - loaded:.4f} total={total:.4f} "
            f"session_speedup={python_s / kernel:.2f}x "
            f"end_to_end_speedup={(feed_s + python_s) / total:.2f}x",
            flush=True,
        )


def batch_job(job):
    symbol, date = job
    day = load_fast_day(prepare_fast_day(SPLIT, symbol, date, CACHE))
    result = run_fast_day(day, "v2_l5", aligned_timer=True)
    return result["net_pnl"]


def timed_batch_job(job):
    start = perf_counter()
    pnl = batch_job(job)
    return pnl, perf_counter() - start


def reference():
    path = ROOT / "outputs/mm_v2_ablation_report.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        return (
            report["variants"]["v2_l5"]["sleeves"]["Top-8"],
            report["train"] + report["holdout"],
            report["daily"],
        )
    symbols = sorted(p.name for p in SPLIT.glob("*.SZ"))
    dates = sorted(set.intersection(*(verified_dates(SPLIT / s) for s in symbols)))
    if len(symbols) != 25 or len(dates) != 17:
        raise ValueError(f"expected 17 common verified dates, got {dates}")
    rule, risk = settings()
    daily = {s: {} for s in symbols}
    print(f"{path.name} absent, rebuilding v2_l5 reference with Python", flush=True)
    with ProcessPoolExecutor(6) as pool:
        members = symbols
        for phase in (dates[:8], dates[8:]):
            jobs = [(s, d, rule, risk, "L2_base", ("v2_l5",)) for d in phase for s in members]
            for i, (s, d, row) in enumerate(pool.map(run_day, jobs), 1):
                daily[s][d] = row
                if i % 25 == 0:
                    print(f"reference {phase[0]} {i}/{len(jobs)}", flush=True)
            if phase == dates[:8]:
                members = train_selection(daily, phase, "v2_l5")[1]["Top-8"]
    return members, dates, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()
    for i, symbol in enumerate(("159915.SZ", "159967.SZ", "159792.SZ")):
        single(symbol, warmup=i == 0)
    if args.single_only:
        return
    members, dates, daily = reference()
    jobs = [(s, d) for d in dates for s in members]
    assert len(jobs) == 136
    print("Top-8 " + ", ".join(members), flush=True)
    t = perf_counter()
    for s, d in jobs:
        prepare_fast_day(SPLIT, s, d, CACHE)
    print(f"136 cache preparation/check {perf_counter() - t:.3f}s", flush=True)
    for workers in (1, 6):
        t = perf_counter()
        if workers == 1:
            results = list(map(timed_batch_job, jobs))
        else:
            with ProcessPoolExecutor(workers) as pool:
                results = list(pool.map(timed_batch_job, jobs))
        elapsed = perf_counter() - t
        pnl, times = zip(*results)
        for (s, d), actual in zip(jobs, pnl):
            expected = daily[s][d]["v2_l5"]["net_pnl"]
            assert actual == expected, (s, d, actual, expected)
        print(
            f"{workers} worker(s) 136/136 exact PnL {elapsed:.4f}s {elapsed / 136:.4f}s/day "
            f"median job={median(times):.4f}s max={max(times):.4f}s "
            f"within 0.5s={sum(t <= 0.5 for t in times)}/136",
            flush=True,
        )


if __name__ == "__main__":
    main()
