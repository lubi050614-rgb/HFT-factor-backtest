"""ARR review probes. Run from ETFbacktest on capped worker. No production code changes."""
import json
import inspect
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from hft_platform import arr_mc as mc, arr_screen as screen, fast_engine as eng, fast_arr, fifo
from hft_platform.data import load_day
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
    with patch.object(eng,"_run",delayed_kernel):
        actual["benchmark_with_delayed_refresh"] = baseline(day,1000000,2000000,2000000)
    return actual


def alternative_kernel():
    """Isolate one timing predicate on the same compiled engine, never edit the module on disk."""
    code = inspect.getsource(eng._run.py_func)
    assert code.count("refresh == now") == 1
    code = code.replace("refresh == now","0 <= refresh <= now <= refresh + c.entry + c.resp")
    env = dict(vars(eng))
    exec(code.replace("@njit(cache=True)","@njit(cache=False)"),env)
    return env["_run"]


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
    # Same parquet metadata, old semantics and changed engine.
    with TemporaryDirectory() as root:
        folder = Path(root)/SYMBOL/DATE
        folder.mkdir(parents=True)
        for name in ("order","trade","quote"):
            (folder/f"{name}.parquet").touch()
        args = SimpleNamespace(arr_engine="python", split_root=Path(root), arr_cache_dir=Path(root))
        sig = [2,str(folder.resolve()), [[f.stat().st_size,f.stat().st_mtime_ns]
               for f in (folder/"order.parquet",folder/"trade.parquet",folder/"quote.parquet")]]
        cache = args.arr_cache_dir/f"{SYMBOL}_{DATE}.json"
        cache.write_text(json.dumps(dict(signature=sig,day={"old_semantics":True})))
        for engine in ("python","numba"):
            args.arr_engine = engine
            out["cache_"+engine] = bench.calibration_day((SYMBOL,DATE,args))[2]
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
    folder = split/SYMBOL/DATE
    config = dict(instrument=SYMBOL,exchange="SZSE",raw_path_template=str(folder),feed_latency_ns=0)
    snapshots,stats = load_day(config,folder,DATE,fifo=True)
    history = stats["_fifo"][0]
    out = {"symbol":SYMBOL, "date":DATE, "data_hash":stats["data_hash"]}
    for name,special in (("screen",False),("snapshot_with_special",True)):
        out[name] = summarize(mc.estimate_day_arr(snapshots,history,offsets=screen.OFFSETS,
                                                 price_special_orders=special))
    day = eng.load_fast_day(eng.prepare_fast_day(split,SYMBOL,DATE,".cache/fast_days"))
    out["comparison"] = summarize(fast_arr.estimate_day_arr_fast(day,offsets=screen.OFFSETS))
    out["clock_comparison"] = clocks(day)
    return out


if __name__=="__main__":
    delayed_kernel = alternative_kernel()
    print(json.dumps(dict(synthetic=synthetic(), sample=sample()),indent=2,default=float))

