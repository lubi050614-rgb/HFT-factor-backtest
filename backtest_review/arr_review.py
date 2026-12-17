"""ARR review probes. Run from ETFbacktest on capped worker. No production code changes."""
import json
from pathlib import Path
from types import SimpleNamespace
import math
from hft_platform import arr_mc as mc, arr_screen as screen, fast_engine as eng, fast_arr, fifo
import compare_arr_vs_robust as bench

NS = mc.NS
SYMBOL, DATE = "159915.SZ", "20260901"


def order(t, i, side="B", price=10000):
    return ((5580 + t)*NS, i, "order", dict(exchange_order_id=i, order_code=side, price=price,
                                           volume=10000, order_type="0"))


def baseline(day, feed, entry, resp):
    res = eng.run_fast_day(day, "baseline_sym", aligned_timer=True, feed_latency_ns=feed,
        execution=dict(bench.EXECUTION,entry_latency_ns=entry,resp_latency_ns=resp))
    return {k:res[k] for k in ("quotes_sent","orders_sent","cancels_sent","fills","turnover","net_pnl","max_abs_net_inv")}


def clocks(day):
    actual = {name:baseline(day, *clock) for name,clock in {
        "zero":(0,0,0), "entry_only":(0,2000000,0), "resp_only":(0,0,2000000),
        "benchmark":(1000000,2000000,2000000)}.items()}
    return actual


def synthetic():
    # A resting book without fills. BBO stays fixed and updates every five seconds.
    tape = [order(-1,1), order(-1,2,"S",10010)] + [
        order(i*5,3+i) for i in range(12)]
    out = {"four_windows":clocks(eng.build_fast_day_from_history(tape))}
    # Same preceding history, different first quote update after 09:33:00.
    rows = []
    for price in (10000,9900):
        # Use a non-crossing book with the same 09:33 bid, then better bids.
        history = [order(-1,1,price=9800),order(-1,2,"S",10010),
                   order(1,3,price=price),order(15,4,price=price)]
        events = fifo.build_l3_market_events(history,feed_latency_ns=0,price_special_orders=True)
        slow = mc.estimate_day_arr(events,history,price_special_orders=True)
        fast = fast_arr.estimate_day_arr_fast(eng.build_fast_day_from_history(history))
        rows.append(dict(quote_at_plus_1=price,probes=slow["offsets"][0]["B"]["probe_count"],
                         python_qty=slow["probe_qty"],numba_qty=fast["probe_qty"]))
    out["future_size"] = rows
    return out


def summarize(arr):
    row = {"qty":arr["probe_qty"],"sigma_gk":float(arr["sigma_gk_px"])}
    for side,c in arr["offsets"][0].items():
        row[side] = {k:c[k] for k in ("probe_count","touch_count","fill_count","full_fill_count",
                       "filled_qty_sum","positive_fill_rate","quantity_fill_rate","lam")}
        row[side]["marked_5s"] = c["marks"][5]
    params, _ = screen.period_parameters([arr],5)
    row["formula_pnl_5s"] = mc.formula_daily_pnl(**params)["daily_pnl"]
    return row


def sample():
    split = Path("data/etf_split").resolve()
    events, history = screen.load_fifo_day(SYMBOL, DATE, split, ".cache/screen")
    out = {"symbol":SYMBOL, "date":DATE}
    out["screen"] = summarize(mc.estimate_day_arr(events,history,offsets=screen.OFFSETS,
                                                  price_special_orders=True))
    del events, history
    day = eng.load_fast_day(eng.prepare_fast_day(split,SYMBOL,DATE,".cache/fast_days"))
    out["comparison"] = summarize(fast_arr.estimate_day_arr_fast(day,offsets=screen.OFFSETS))
    out["clock_comparison"] = clocks(day)
    for engine in ("numba", "python"):
        config = SimpleNamespace(arr_engine=engine, split_root=split,
            arr_cache_dir=Path(".cache/arr"), fast_cache_dir=Path(".cache/arr_fast"))
        for _ in range(2):
            arr = bench.calibration_day((SYMBOL, DATE, config))[2]["arr"]
            stats = summarize(arr)
            for key, expected in out["screen"].items():
                if isinstance(expected, dict):
                    for metric, value in expected.items():
                        if not math.isclose(value, stats[key][metric], rel_tol=1e-11, abs_tol=1e-12):
                            raise AssertionError((engine,key,metric))
                elif not math.isclose(expected, stats[key], rel_tol=1e-11, abs_tol=1e-12):
                    raise AssertionError((engine,key))
        out["calibration_"+engine] = stats
    return out


if __name__=="__main__":
    print(json.dumps(dict(synthetic=synthetic(), sample=sample()),indent=2,default=float))

