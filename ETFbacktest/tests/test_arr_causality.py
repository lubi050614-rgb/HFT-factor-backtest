"""Timing, sizing and calendar regressions with no real data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from hft_platform import arr_mc as mc, arr_screen, fast_arr, fast_engine as eng, fifo
import compare_arr_vs_robust as bench
from experiment_arr_mc import verified_dates


def order(t, i, side="B", price=10000):
    return ((5580 + t)*mc.NS, i, "order", dict(exchange_order_id=i, order_code=side,
            price=price, volume=10000, order_type="0"))


class Causality(unittest.TestCase):
    def test_four_windows(self):
        tape = [order(-1, 1), order(-1, 2, "S", 10010)] + [order(i*5, 3+i) for i in range(12)]
        day = eng.build_fast_day_from_history(tape)
        ms = 10**6
        for f, e, r in ((0,0,0), (0,2,0), (0,0,2), (1,2,2)):
            with self.subTest(clock=(f,e,r)):
                result = eng.run_fast_day(day, "baseline_sym", aligned_timer=True, feed_latency_ns=f*ms,
                    execution=dict(bench.EXECUTION, entry_latency_ns=e*ms, resp_latency_ns=r*ms))
                self.assertEqual(result["orders_sent"], 8)
                self.assertEqual(result["fills"], 0)

    def test_refresh_waits_once_and_expires(self):
        now = 5580*mc.NS
        for delay in (0, 4000000, 15*mc.NS):
            for status in ("FILLED", "CANCELLED", "REJECTED"):
                strategy = mc.SymmetricMM(100, 500, 500, 0, .001)
                strategy.depth = (((1., 500),), ((1.001, 500),))
                ctx = SimpleNamespace(working={1, 2}, now=now+delay, position=500)
                self.assertEqual(len(strategy.on_timer(ctx, now)), 2)
                def report(i, state):
                    return strategy.on_order_event(ctx, dict(order_id=i, status=state))
                self.assertFalse(report(1, "PARTIALLY_FILLED"))
                self.assertFalse(report(3, "CANCELLED"))
                ctx.working.remove(1)
                self.assertFalse(report(1, "CANCELLED"))
                self.assertFalse(report(1, "CANCELLED"))
                ctx.working.clear()
                self.assertEqual(len(report(2, status)), 2 if delay < 15*mc.NS else 0)
                self.assertFalse(report(2, status))

    def test_first_probe_ignores_next_bid(self):
        for price in (10000, 9900):
            tape = [order(-1, 1, price=9800), order(-1, 2, "S", 10010),
                    order(1, 3, price=price), order(15, 4, price=price)]
            events = fifo.build_l3_market_events(tape, feed_latency_ns=0, price_special_orders=True)
            day = eng.build_fast_day_from_history(tape)
            for estimator, args in ((mc.estimate_day_arr, (events, tape)),
                                    (fast_arr.estimate_day_arr_fast, (day,))):
                result = estimator(*args, price_special_orders=True)
                self.assertEqual(result["ref_mid"], .9905)
                self.assertEqual(result["probe_qty"], 20100)
                self.assertEqual(result["offsets"][0]["B"]["probe_count"], 1)
                for bad in ((), (0, 0)):
                    with self.assertRaisesRegex(ValueError, "unique"):
                        estimator(*args, offsets=bad)

    def test_skip_locked_before_manifest_or_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            symbol = "159915.SZ"
            for date in ("20260915", "20261012", "20260803"):
                path = root/symbol/date
                path.mkdir(parents=True)
                (path/"manifest.json").write_text('{"status":"ok","reconciliation":{"verified":true}}'
                                                  if date == "20260803" else "forbidden")
            self.assertEqual(arr_screen.common_dates(root), ["20260803"])
            self.assertEqual(verified_dates(root/symbol), {"20260803"})
            self.assertEqual(bench.discover(root)[1], ["20260803"])
            with patch.object(arr_screen, "_locked", return_value=True):
                self.assertEqual(verified_dates(root/symbol), set())
                with self.assertRaises(ValueError):
                    bench.calibration_day((symbol, "20260803", None))
            with self.assertRaises(ValueError):
                arr_screen.check_dates(["20260901"], training=True)
            for func in (bench.calibration_day, bench.robust_day):
                with self.assertRaises(ValueError):
                    func((symbol, "20261012", None))
