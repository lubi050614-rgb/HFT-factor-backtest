import sys
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.arr_mc import _AlignedSession
from hft_platform.data import load_day
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import audited_events
from hft_platform.strategy import Cancel, Context, OrderIntent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_mm_stress as stress


class Latency(unittest.TestCase):
    def test_shift_equals_independently_loaded_audited_feed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            start = datetime(2026, 9, 1, 1, 33)

            def row(ms, **fields):
                return dict(wind_code="159992.SZ", ts=start+timedelta(milliseconds=ms), **fields)

            quote = row(0, acc_volume=0, trade_count=0)
            for side, price in (("bid", 10000), ("ask", 10010)):
                for level in range(1, 11):
                    quote[f"{side}_price_{level}"] = price if level == 1 else 0
                    quote[f"{side}_volume_{level}"] = 100 if level == 1 else 0
            tables = dict(quote=[quote],
                          order=[row(ms, exchange_order_id=oid, order_code=side, order_type=kind,
                                     price=px, volume=100) for ms, oid, side, kind, px in
                                 [(1, 1, "B", "0", 10000), (2, 2, "S", "0", 10010), (3, 3, "B", "U", 0)]],
                          trade=[row(4, trade_id=4, bid_order_id=3, ask_order_id=0, trade_code="C",
                                     bs_flag="S", price=0, volume=100)])
            for kind, rows in tables.items():
                pq.write_table(pa.Table.from_pylist(rows), root/(kind + ".parquet"))

            def load(feed):
                cfg = dict(instrument="159992.SZ", exchange="SZSE", cache_dir="cache",
                           raw_path_template=str(root), feed_latency_ns=feed)
                events, stats = load_day(cfg, root, "20260901", fifo=True)
                return audited_events(events, stats["_fifo"])

            baseline = load(stress.FEED)
            self.assertEqual([(e.kind, e.invalid) for e in baseline],
                             [("quote", True), ("quote", False), ("invalid", True)])
            for feed, _, _ in stress.PROFILES.values():
                self.assertEqual(stress.shifted(baseline, feed), load(feed))
            self.assertEqual(baseline, load(stress.FEED))
            self.assertEqual(len(list((root/"cache").glob("*.pkl"))), 5)


class AccountingAndCapacity(unittest.TestCase):
    def test_fee_tiers_match_partial_fill_ledger(self):
        for tier in stress.TIERS:
            rule = dict(type="etf", minimum=0, commission=Decimal(tier)/10000, multiplier=1, t_plus=0)
            book = Portfolio(100000)
            buy = OrderIntent("BUY", 1.001, 300, "GTX")
            sell = OrderIntent("SELL", 1.009, 100, "GTX")
            first, _ = book.fill(buy, 100, buy.price, rule, 0)
            second, _ = book.fill(buy, 200, buy.price, rule, first)
            third, _ = book.fill(sell, 100, sell.price, rule, 0)
            net = book.equity(1.005, rule) - 100000
            self.assertEqual(stress.pnl("1.600", first+second+third, tier), net)

    def test_bbo_measures_visible_side_and_strict_boundary(self):
        session = object.__new__(stress.StressSession)
        session.depth = (((1., 2000),), ((1.001, 1000),))
        actions = [OrderIntent("BUY", 1., 100, "GTX"), OrderIntent("SELL", 1.001, 100, "GTX"), Cancel(1)]
        with patch.object(_AlignedSession, "submit") as submit:
            session.submit(actions)
            submit.assert_called_once_with(actions)
        row = dict(gross_exact="0", turnover_exact="0", fills=0, ofi_cancels=0, quotes=session.measured,
                   ratio_sum=session.ratio_sum, depth_sum=session.depth_sum, quantity_sum=session.quantity_sum,
                   over=session.over)
        result = stress.summarize([[row]], 10000)
        self.assertAlmostEqual(result["mean_bbo_ratio_pct"], 7.5)
        self.assertAlmostEqual(result["qty_to_mean_bbo_pct"], 100*200/3000)
        self.assertEqual(result["quotes_over_5pct_bbo"], 50)

    def test_portfolio_sharpe_uses_aligned_daily_pnl(self):
        def sleeve(gross):
            return dict(gross_exact=str(gross), turnover_exact="10000", quotes=0,
                        depth_sum=0, quantity_sum=0, ratio_sum=0, over=0, fills=0, ofi_cancels=0)

        # Opposing daily movements give a constant three-sleeve portfolio.
        days = [[sleeve(1), sleeve(2), sleeve(3)], [sleeve(3), sleeve(2), sleeve(1)]]
        summary = stress.summarize(days, 20000)
        self.assertEqual(Decimal(summary["fees"]["0.6"]["total_pnl"]), Decimal("2.8"))
        self.assertIsNone(summary["fees"]["0.6"]["sharpe"])
        self.assertAlmostEqual(summary["annual_return_pct"], 100*252*1.4/100000)
        self.assertIsNone(summary["mean_bbo_ratio_pct"])
        self.assertIsNone(summary["quotes_over_5pct_bbo"])

    def test_lot_sizes_and_inventory_boundary(self):
        previous = 0
        for size in stress.SIZES:
            qty, cap = stress.sizing(1.5175, size, 100)
            self.assertGreater(qty, previous)
            self.assertEqual(qty % 100, 0)
            self.assertLessEqual(qty*1.5175, size)
            self.assertEqual(cap, 5*qty)
            previous = qty
            for net, allowed in ((cap, ["SELL"]), (-cap, ["BUY"]), (cap-qty, ["BUY", "SELL"])):
                strategy = ASOFIMM(qty, cap, cap, **stress.GRID["tight"])
                ctx = Context(5598*10**9, 5000000, cap+net, (), 5000000)
                actions = strategy.on_market(ctx, (((1.517, 1000),), ((1.518, 1000),)), ())
                self.assertEqual([a.side for a in actions], allowed)
                for a in actions:
                    self.assertLessEqual(abs(net + (a.qty if a.side == "BUY" else -a.qty)), cap)


if __name__ == "__main__":
    unittest.main()
