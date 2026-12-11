import math
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform import arr_screen as screen


class ArrivalCurveTests(unittest.TestCase):
    def test_known_curve_in_ticks(self):
        d = [.5, 1.5, 2.5, 3.5, 4.5]
        fit = screen.fit_arrival_curve(d, [.4*math.exp(-.7*x) for x in d])
        self.assertEqual((fit["flag"], fit["valid_points"]), ("ok", 5))
        for key, expected in (("A", .4), ("k", .7), ("r2", 1.)):
            self.assertAlmostEqual(fit[key], expected)

    def test_poisson_mle_arrival_curve_with_zero_counts(self):
        # The perturbation [0, 0, -1, 2, -1] leaves both sufficient statistics
        # (sum of counts and their distance-weighted sum) unchanged.
        d = range(5)
        counts = [16, 8, 3, 4, 0]
        rates = [n/100 for n in counts]
        fit = screen.fit_arrival_curve(d, rates, counts=counts, exposures=[100]*5)
        self.assertEqual((fit["method"], fit["flag"], fit["valid_points"]), ("poisson_mle", "ok", 5))
        self.assertAlmostEqual(fit["A"], .16)
        self.assertAlmostEqual(fit["k"], math.log(2))
        self.assertGreater(abs(screen.fit_arrival_curve(d, rates)["k"]-math.log(2)), .1)
        self.assertEqual(screen.fit_arrival_curve(d, rates, counts=[1, 0, 0, 0, 0],
                                                  exposures=[100]*5)["flag"], "insufficient_data")

    def test_fit_fallbacks(self):
        self.assertEqual(screen.fit_arrival_curve(range(4), [1., 0., -1., .4]),
                         dict(A=None, k=None, r2=None, valid_points=2, flag="insufficient_data"))
        for rates in ([1, .01, .9], [1, 1, 1], [1, 2, 4]):
            self.assertEqual(screen.fit_arrival_curve(range(3), rates)["flag"], "model_unfit")


class CoarseTests(unittest.TestCase):
    def test_session_aggregation_and_selection(self):
        dates = ["20260901", "20260902"]
        with TemporaryDirectory() as tmp:
            for i, d in enumerate(dates):
                folder = Path(tmp)/d
                folder.mkdir()
                rows = []
                for j, (symbol, trades, amount) in enumerate((
                    ("159111.SZ", 6000, 55e6), ("159222.SZ", 5500, 100e6),
                    ("159333.SZ", 4999, 100e6), ("159444.SZ", 9000, 49e6),
                    ("159555.SZ", 8000, 80e6), ("159666.SZ", 8000, 80e6),
                    ("159111.SH", 99999, 999e6))):
                    if i and j == 4:
                        continue
                    def quote(hour, minute, gap):
                        # UTC 01:33 / 06:54 are the Shanghai session boundaries.
                        return dict(wind_code=symbol, ts=datetime(2026, 9, 1+i, hour, minute, tzinfo=timezone.utc),
                                    acc_amount=amount, acc_volume=24000, trade_count=trades+i,
                                    bid_price_1=10000, ask_price_1=10000+gap,
                                    bid_volume_1=250, ask_volume_1=400)
                    rows.extend([quote(1, 33, 10)]*500)
                    rows.extend([quote(6, 54, 30)]*(499 if j == 5 else 500))
                    rows.extend([quote(3, 28, 100), quote(5, 2, 100), quote(2, 0, 0)])
                    rows.append(dict(quote(7, 0, 20), acc_volume=48000, trade_count=0))
                # Multiple row groups and batches, with symbols crossing both boundaries.
                table = pa.Table.from_pylist(rows)
                with pq.ParquetWriter(folder/"quote.parquet", table.schema) as writer:
                    for part in table.to_batches(max_chunksize=437):
                        writer.write_batch(part)
            original_batches = pq.ParquetFile.iter_batches
            def small_batches(file, *, columns):
                self.assertEqual(columns, screen.COLUMNS)
                return original_batches(file, batch_size=731, columns=columns)
            with patch.object(pq.ParquetFile, "iter_batches", small_batches):
                result = screen.coarse_filter_quotes(Path(tmp), dates, top_n=1)
        by_symbol = {r["symbol"]: r for r in result["symbols"]}
        self.assertEqual(result["selected"], ["159111.SZ"])
        self.assertNotIn("159111.SH", by_symbol)
        r = by_symbol["159111.SZ"]
        self.assertEqual(r["days_present"], 2)
        self.assertEqual(r["valid_quotes_per_day"], 1000)
        self.assertAlmostEqual(r["mean_mid"], 1.001)
        self.assertAlmostEqual(r["tick_over_mid"], .001/1.001)
        self.assertEqual(r["mean_trade_count"], 6000.5)
        self.assertEqual(r["lock_1tick_ratio"], .5)
        self.assertEqual(r["mean_spread_ticks"], 2.)
        self.assertEqual(r["queue_depth_ratio"], 1.25)
        for code, why in (("222", "outside_top_n"), ("333", "low_trade_count"), ("444", "low_amount"),
                          ("555", "missing_days"), ("666", "insufficient_quotes")):
            self.assertEqual(by_symbol[f"159{code}.SZ"]["reasons"], [why])

    def test_incremental_split(self):
        with patch.object(screen.etl, "split_day") as split:
            screen.split_candidates(Path("raw"), Path("split"), ["20260901"], ["159111.SZ"])
        split.assert_called_once_with(Path("raw/20260901"), "20260901", ["159111.SZ"], Path("split"),
                                      skip_existing=True, verify=True)


class StabilityTests(unittest.TestCase):
    def test_classification_priority_and_negative_edge(self):
        base = dict(buy=dict(A=.4, flag="ok"), sell=dict(A=.1, flag="model_unfit"),
                    top30_day_ratio=.5, queue_depth_ratio=10., lock_1tick_ratio=.89,
                    formula_pnl_5s=-1., formula_pnl_1s=1.)
        for change, tier, reason in (
            ({}, "candidate", "passed_arr_and_stability"),
            (dict(lock_1tick_ratio=.9), "confirm_robust", "spread_locked_needs_fifo_confirm"),
            (dict(top30_day_ratio=.49, lock_1tick_ratio=.95), "rejected", "unstable_or_low_rank"),
            (dict(queue_depth_ratio=10.01, top30_day_ratio=0.), "rejected", "queue_too_long")):
            result = screen.classify(dict(base, **change))
            self.assertEqual((result["tier"], result["reason"]), (tier, reason))
            self.assertIn("model_unfit", result["flags"])
            self.assertIn("asymmetric_liquidity", result["flags"])
            self.assertFalse(result["positive_formula_5s"])
            self.assertTrue(result["positive_formula_1s"])

    def test_holdout_and_top30(self):
        rows = []
        for i in range(4):
            rows.append(dict(symbol=str(i), daily={
                "a": dict(formula_pnl_5s=i, formula_pnl_1s=-i),
                "b": dict(formula_pnl_5s=-i, formula_pnl_1s=-i)},
                train=dict(formula_pnl_5s=i, mc_sharpe=i),
                holdout=dict(formula_pnl_5s=-i, mc_sharpe=i)))
        rho = screen.stability(rows, ["a", "b"])
        self.assertEqual([r["top30_day_ratio"] for r in rows], [.5]*4)
        self.assertEqual([r["top30_day_ratio_1s"] for r in rows], [1, 1, 0, 0])
        self.assertAlmostEqual(rho["mc_sharpe"], 1.)
        self.assertAlmostEqual(rho["formula_pnl_5s"], -1.)

    def test_scores_fallback_and_paired_fifo(self):
        cell = dict(half_edge=.0005, as_px={1: .0001, 5: .0008})
        arr = dict(mean_mid=1., trading_seconds=10, sigma_px=.0001, mean_half_spread_px=.0005,
                   offsets={d: {s: dict(cell, lam=.1 if d == 0 else 0.) for s in ("B", "S")}
                            for d in screen.OFFSETS})
        dates = ["20260901", "20260902"]
        summary = screen.summarize_symbol({d: dict(arr=arr) for d in dates}, dates,
                                          SimpleNamespace(n_paths=50, fee_rate=.00006, seed=42))
        self.assertGreater(summary["formula_pnl_1s"], 0)
        self.assertLess(summary["formula_pnl_5s"], 0)
        self.assertEqual(summary["buy"]["curve_lambda"], [.1, 0., 0., 0., 0.])
        self.assertEqual(summary["buy"]["flag"], "insufficient_data")
        self.assertEqual(summary["train"], summary["holdout"])
        truth = {s: {d: dict(daily_pnl=i+j) for j, d in enumerate(dates)}
                 for i, s in enumerate(("a", "b", "c"))}
        rows = [dict(symbol=s, mc_sharpe=i, formula_pnl_5s=-i) for i, s in enumerate(truth)]
        rho = screen.compare_fifo(rows, truth)["spearman"]
        self.assertAlmostEqual(rho["formula_pnl_5s"]["real_mean_pnl"], -1)
        self.assertAlmostEqual(rho["mc_sharpe"]["real_sharpe"], 1)


if __name__ == "__main__":
    unittest.main()

