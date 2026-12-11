import math
from numbers import Integral
from pathlib import Path
from time import perf_counter
import unittest

from hft_platform import arr_mc, fast_arr, fast_engine, fifo
from hft_platform.data import load_day


OFFSETS = (0, 1, 2, 3, 4)
ROOT = Path(__file__).resolve().parents[1]
SYMBOL, DATE = "159915.SZ", "20260901"
SPLIT = ROOT / "data" / "etf_split"


def synthetic():
    rows = []

    def add(sec, kind, **fields):
        oid = len(rows) + 1
        fields["exchange_order_id" if kind == "order" else "trade_id"] = oid
        rows.append((round((sec-28800)*arr_mc.NS), oid, kind, fields))
        return oid

    def order(sec, side, px, vol, typ="0"):
        return add(sec, "order", order_code=side, order_type=typ, price=px, volume=vol)

    def trade(sec, bid, ask, px, vol, bs="S"):
        return add(sec, "trade", bid_order_id=bid, ask_order_id=ask, price=px, volume=vol,
                   trade_code="0" if bid and ask else "C", bs_flag=bs)

    # Deep resting levels survive every cycle. The temporary top levels are
    # removed before, at, or after prints to exercise FIFO rank cutoffs.
    order(34199, "B", 9900, 1000)
    order(34200, "S", 10100, 1000)
    for t in (34380, 34395, 34410, 36000, 46980, 52200):
        bid_qty = 400 if t == 34395 else 100
        ask_qty = 400 if t == 34410 else 100
        bid = order(t, "B", 10000, bid_qty)
        ask = order(t, "S", 10010, ask_qty)
        # Through prints touch the probe at offset zero even with an older head.
        trade(t+1, bid, ask, 9960, 20)
        trade(t+2, bid, ask, 10050, 20, "B")
        trade(t+3, bid, 0, 0, bid_qty-40)
        trade(t+3, 0, ask, 0, ask_qty-40)
        bid = order(t+4, "B", 10000, 140)
        ask = order(t+4, "S", 10010, 140)
        trade(t+4, bid, ask, 10000, 100)
        trade(t+5, bid, ask, 10010, 40, "B")
        special = order(t+8, "B", 0, 30, "U")
        cross = order(t+9, "S", 0, 30, "1")
        trade(t+10, special, cross, 9900, 30)
    order(52215, "B", 9910, 10)
    order(52230, "S", 10090, 10)
    order(52245, "B", 10090, 10)  # Final invalidation extends the probe grid.
    return rows


class FastARR(unittest.TestCase):
    def parity(self, expected, actual, path="arr", rtol=1e-12):
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys(), path)
            for k, v in expected.items():
                self.parity(v, actual[k], f"{path}.{k}", rtol)
        elif isinstance(expected, (tuple, list)):
            self.assertIsInstance(actual, type(expected), path)
            self.assertEqual(len(expected), len(actual), path)
            for i, (left, right) in enumerate(zip(expected, actual)):
                self.parity(left, right, f"{path}[{i}]", rtol)
        elif isinstance(expected, Integral):
            self.assertIsInstance(actual, Integral, path)
            self.assertEqual(expected, actual, path)
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(expected, actual, rel_tol=rtol, abs_tol=1e-12),
                            f"{path}: {expected} != {actual}")
        else:
            self.assertEqual(expected, actual, path)

    def test_synthetic(self):
        rows = synthetic()
        day = fast_engine.build_fast_day_from_history(rows)
        for special in (True, False):
            events = fifo.build_l3_market_events(rows, feed_latency_ns=0, price_special_orders=special)
            for options in (dict(qty=100), dict(qty=None, ttl_s=7.5, probe_interval_s=15)):
                with self.subTest(special=special, options=options):
                    opts = dict(offsets=OFFSETS, price_special_orders=special, **options)
                    expected = arr_mc.estimate_day_arr(events, rows, **opts)
                    self.parity(expected, fast_arr.estimate_day_arr_fast(day, **opts))
                    buy = expected["offsets"][0]["B"]
                    self.assertGreater(buy["filled_qty_sum"], 0)
                    far_buy = expected["offsets"][2]["B"]
                    self.assertGreater(far_buy["filled_qty_sum"],
                                       far_buy["full_fill_count"] * expected["probe_qty"])
                    self.assertTrue(all(g["probes"] for g in buy["queue_regimes"].values()))
                    self.assertTrue(all(g["probes"] for g in buy["intraday"].values()))

    def test_invalid_inputs(self):
        day = fast_engine.build_fast_day_from_history(synthetic())
        for options in (dict(qty=True), dict(qty=1.5), dict(qty=0), dict(ttl_s=0),
                        dict(ttl_s=16, probe_interval_s=15)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fast_arr.estimate_day_arr_fast(day, **options)

    def test_no_active_quotes(self):
        rows = synthetic()[:2]
        day = fast_engine.build_fast_day_from_history(rows)
        events = fifo.build_l3_market_events(rows, feed_latency_ns=0, price_special_orders=True)
        with self.assertRaisesRegex(ValueError, "no valid active quotes"):
            arr_mc.estimate_day_arr(events, rows, price_special_orders=True)
        with self.assertRaisesRegex(ValueError, "no valid active quotes"):
            fast_arr.estimate_day_arr_fast(day)

    @unittest.skipUnless((SPLIT / SYMBOL / DATE).is_dir(), "real SZSE day unavailable")
    def test_real_day(self):
        folder = SPLIT / SYMBOL / DATE
        cfg = dict(instrument=SYMBOL, exchange="SZSE", raw_path_template=str(folder),
                   feed_latency_ns=0, price_special_orders=True)
        _, stats = load_day(cfg, folder, DATE, fifo=True)
        rows = stats["_fifo"][0]
        events = fifo.build_l3_market_events(rows, feed_latency_ns=0, price_special_orders=True)
        expected = arr_mc.estimate_day_arr(events, rows, offsets=OFFSETS, price_special_orders=True)
        day = fast_engine.load_fast_day(fast_engine.prepare_fast_day(
            SPLIT, SYMBOL, DATE, ROOT / ".cache" / "fast_days"))
        fast_arr.estimate_day_arr_fast(day, OFFSETS)
        timings = {}
        start = perf_counter()
        actual = fast_arr.estimate_day_arr_fast(day, OFFSETS, timings=timings)
        elapsed = perf_counter()-start
        print(f"{SYMBOL} {DATE} warm ARR kernel {timings['kernel_s']:.4f}s, total {elapsed:.4f}s")
        self.parity(expected, actual, rtol=1e-11)
        self.assertLess(timings["kernel_s"], .15)
