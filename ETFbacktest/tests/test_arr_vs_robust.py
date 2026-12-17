"""Synthetic regression cases for the date split, screening funnel and OOS comparison."""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hft_platform import arr_mc, arr_screen
import compare_arr_vs_robust as bench


class SplitTests(unittest.TestCase):
    def test_benchmark_freezes_both_models_before_first_holdout_job(self):
        symbols = ["a", "b"]
        train, held = ["20260803", "20260804"], ["20260903"]
        args = SimpleNamespace(split_root=Path("."), symbols=None, train_days=2, workers=1,
                               fee_rate=.00006, n_paths=10, seed=42, min_stability_ratio=.5)
        calibrated, replayed, frozen = [], [], []

        def calibrate(job):
            symbol, date, _ = job
            calibrated.append((symbol, date))
            return symbol, date, {}

        def summarize(symbol, days, model, **kwargs):
            self.assertEqual(list(days), train)
            daily = {d: dict(formula_pnl_5s=0, formula_pnl_1s=0) for d in days}
            row = dict.fromkeys(bench.FACTORS, 0)
            frozen.append((symbol, model))
            return dict(row, symbol=symbol, daily=daily, formula_pnl_1s=0,
                        buy=dict(A=1, flag="ok"), sell=dict(A=1, flag="ok"),
                        mc_mean_pnl=0, mc_std_pnl=0, mc_p5_pnl=0, mc_p95_pnl=0, mc_mean_fills=0)

        def replay(job):
            symbol, date, _ = job
            self.assertCountEqual(frozen, [(s, m) for s in symbols for m in bench.MODELS])
            replayed.append((symbol, date))
            row = dict(net_pnl=1, fills=1, real_full_fills=.5)
            return symbol, date, dict.fromkeys(bench.STRATEGIES, row)

        with (patch.object(bench, "discover", return_value=(symbols, train + held)),
              patch.object(bench, "ProcessPoolExecutor", ThreadPoolExecutor),
              patch.object(bench, "calibration_day", calibrate),
              patch.object(bench, "summarize_calibration_model", summarize),
              patch.object(bench, "robust_day", replay)):
            report = bench.benchmark(args)
        self.assertEqual(calibrated, [(s, d) for s in symbols for d in train])
        self.assertEqual(replayed, [(s, d) for s in symbols for d in held])
        self.assertEqual(report["arr"]["v2"]["b"]["tier"], "rejected")
        self.assertEqual(report["comparison_a"]["legacy"]["symbol_days"], 2)

    def test_symbol_subset_uses_the_full_verified_calendar(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for symbol, dates in (("159111.SZ", (1, 2, 3, 15)), ("159222.SZ", (1, 2, 15)),
                                  ("159333.SZ", (1,)), ("other", (1,))):
                for day in dates:
                    folder = root / symbol / f"202609{day:02}"
                    folder.mkdir(parents=True)
                    manifest = dict(status="ok", reconciliation=dict(verified=symbol != "159333.SZ"))
                    (folder / "manifest.json").write_text(json.dumps(manifest))
            symbols, dates = bench.discover(root)
            self.assertEqual(symbols, ["159111.SZ", "159222.SZ"])
            self.assertEqual(dates, ["20260901", "20260902"])
            self.assertEqual(bench.discover(root, "159111.SZ"), (["159111.SZ"], dates))
            with self.assertRaises(ValueError):
                bench.discover(root, "159333.SZ")

    def test_chronology_and_overlap(self):
        dates = [f"202609{i:02}" for i in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 16, 18, 22, 24, 28, 29, 30)]
        train, test = bench.split_dates(reversed(dates), 9)
        self.assertEqual((train, test), (dates[:9], dates[9:]))
        for sample, count in (([], 1), (dates, 17), (dates, 0), (dates, -1),
                              (dates[:9] + dates[8:], 9)):
            with self.subTest(count=count, sample=sample), self.assertRaises(ValueError):
                bench.split_dates(sample, count)


class ComparisonATests(unittest.TestCase):
    def test_baseline_ratios_ranks_and_day_weighted_interval(self):
        rows, real = {}, {}
        for i, (s, pnl) in enumerate(zip("abc", ([-1, 0, 1], [1, 2], [4]))):
            real[s] = bench.aggregate_robust({
                j: dict(net_pnl=p, fills=10, real_full_fills=(i+1 if i < 2 else 0))
                for j, p in enumerate(pnl)})
            rows[s] = dict(mc_mean_pnl=-i, formula_pnl_5s=i, mc_sharpe=real[s]["sharpe"],
                           mc_std_pnl=(2*i+2)*real[s]["pop_std_pnl"], mc_mean_fills=(1, 6, 12)[i],
                           mc_p5_pnl=0, mc_p95_pnl=1)
        a = bench.evaluate_comparison_a(rows, real)
        for key, expected in dict(spearman_mc_pnl=-1, spearman_formula_pnl=1, spearman_sharpe=1,
                                  mc_over_real_sd_median=3, mc_over_real_sd_mean=3,
                                  mc_over_real_full_fills_median=2, mc_over_real_full_fills_mean=2,
                                  symbol_days=6, coverage_p5_p95=3/6, below_p5=1/6).items():
            self.assertAlmostEqual(a[key], expected, msg=key)
        self.assertEqual([r["hits"] for r in a["per_symbol_coverage"]], [2, 1, 0])
        self.assertEqual(real["a"]["std_pnl"], 1)
        self.assertAlmostEqual(real["b"]["sharpe"], 1.5 / math.sqrt(.5) * math.sqrt(252))
        self.assertEqual(real["c"]["sharpe"], 0)

    def test_undefined_statistics_and_unmatched_universe(self):
        arr = dict(mc_mean_pnl=1, formula_pnl_5s=0, mc_sharpe=0, mc_p5_pnl=0, mc_p95_pnl=0)
        real = dict(mean_pnl=0, sharpe=0, pop_std_pnl=0, mean_full_fills=0, daily_pnls=[0])
        a = bench.evaluate_comparison_a({"x": arr}, {"x": real})
        for key in ("spearman_mc_pnl", "mc_over_real_sd_mean", "mc_over_real_full_fills_median"):
            self.assertIsNone(a[key])
        with self.assertRaises(ValueError):
            bench.evaluate_comparison_a({"x": arr}, {"y": real})


class ComparisonBTests(unittest.TestCase):
    def test_recall_fnr_and_signed_attribution(self):
        rows, real = {}, {}
        # Robust order 01..12. The MC ranks put 02, 03 and 01 at positions 6, 7 and 11.
        order = [4, 5, 6, 7, 8, 2, 3, 9, 10, 11, 1, 12]
        for i in reversed(range(1, 13)):
            s = f"{i:02}"
            real[s] = dict(sharpe=-i, mean_pnl=i)
            rows[s] = dict.fromkeys(bench.FACTORS, -i)
            rows[s].update(mc_sharpe=-order.index(i), queue_net_edge_gap=i, eta=1,
                           tier="rejected" if i in (1, 3, 8, 9, 12) else "candidate",
                           reason=f"reason-{i}")
        b = bench.evaluate_comparison_b(rows, real)
        self.assertEqual(b["top_k_recall"]["mc_sharpe"],
                         dict(top5_hit_top3=0, top5_hit_top5=2/5, top10_hit_top3=2/3, top10_hit_top5=4/5))
        self.assertEqual(set(b["top_k_recall"]["formula_pnl_5s"].values()), {1})
        self.assertEqual(b["robust_top30"], ["01", "02", "03", "04"])
        self.assertEqual(b["fnr_of_rejected"], 2/5)
        self.assertEqual(b["fnr_of_top30"], 2/4)
        self.assertEqual(b["queue_rule"]["rejected_symbols"], ["09","10","11","12"])
        self.assertEqual(b["queue_rule"]["false_negatives"], [])
        self.assertEqual(b["false_negatives"], [
            dict(symbol=f"{i:02}", reason=f"reason-{i}", robust_rank=i,
                 arr_mc_sharpe=-order.index(i), robust_sharpe=-i) for i in (1, 3)])
        for feature, rho in (("queue_net_edge_gap", -1), ("queue_fill_prob_gap", 1)):
            self.assertAlmostEqual(b["attribution"][feature]["sharpe"], rho)
            self.assertAlmostEqual(b["attribution"][feature]["mean_pnl"], -rho)
        self.assertIsNone(b["attribution"]["eta"]["sharpe"])

    def test_small_universe_ties_and_no_rejections(self):
        rows = {s: dict(dict.fromkeys(bench.FACTORS, 0), tier="candidate") for s in "cba"}
        real = {s: dict(sharpe=0, mean_pnl=int(s != "a")) for s in rows}
        b = bench.evaluate_comparison_b(rows, real)
        self.assertEqual(b["robust_top30"], ["b"])
        self.assertEqual(b["queue_rule"]["rejected_symbols"], ["c"])
        rows["b"]["queue_net_edge_gap"] = 1
        self.assertEqual(bench.evaluate_comparison_b(rows, real)["queue_rule"]["fnr_of_top30"], 1)
        self.assertEqual(b["fnr_of_rejected"], 0)
        self.assertEqual(b["false_negatives"], [])
        self.assertEqual(set(b["top_k_recall"]["mc_sharpe"].values()), {1})

    def test_topk_breaks_ties_by_symbol_and_top30_uses_secondary_pnl(self):
        rows = {s: dict(dict.fromkeys(bench.FACTORS, i), tier="candidate")
                for i, s in enumerate("abcdef")}
        real = {s: dict(sharpe=1, mean_pnl=i) for i, s in enumerate("abcdef")}
        b = bench.evaluate_comparison_b(rows, real)
        self.assertEqual(b["top_k_recall"]["mc_sharpe"]["top5_hit_top3"], 2/3)
        self.assertEqual(b["robust_top30"], ["f", "e"])


class CalibrationTests(unittest.TestCase):
    def test_u1_shadow_probes_use_the_causal_book(self):
        start = 5580 * arr_mc.NS  # 09:33:00 Shanghai
        history = []
        for sec, oid, side, price, kind in ((0, 1, "B", 10000, "0"), (0, 2, "S", 10020, "0"),
                                            (1, 3, "B", 0, "U"), (45, 4, "S", 10020, "0")):
            history.append((start + sec*arr_mc.NS, oid, "order", dict(
                exchange_order_id=oid, order_code=side, price=price, volume=100, order_type=kind)))
        events = bench.fifo.build_l3_market_events(history, feed_latency_ns=0, price_special_orders=True)
        for special, count in ((False, 1), (True, 3)):
            arr = arr_mc.estimate_day_arr(events, history, offsets=(0,), price_special_orders=special)
            self.assertEqual(arr["offsets"][0]["B"]["probe_count"], count)

    def test_day_cache_reuses_l3_estimate_and_invalidates_changed_source(self):
        symbol, date = "159111.SZ", "20260901"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(split_root=root, arr_cache_dir=root / "cache", arr_engine="python")
            folder = root / symbol / date
            folder.mkdir(parents=True)
            for name in ("order", "quote", "trade"):
                (folder / f"{name}.parquet").touch()
            history, events = [object()], [object()]
            coarse = {symbol: dict(valid=2, depth=120, acc_volume=480)}
            with (patch.object(bench, "load_day", return_value=([], {"_fifo": [history]})) as load,
                  patch.object(bench.fifo, "build_l3_market_events", return_value=events) as build,
                  patch.object(arr_mc, "estimate_day_arr", return_value={"offsets": {0: {}}}) as estimate,
                  patch.object(arr_screen, "_quote_day", return_value=coarse) as quotes):
                job = symbol, date, args
                result = bench.calibration_day(job)
                self.assertEqual(result[2]["mean_bid1_vol"], 60)
                self.assertEqual(result[2]["mean_vol_per_min"], 2)
                self.assertEqual(bench.calibration_day(job), result)
                self.assertEqual(load.call_count, 1)
                build.assert_called_once_with(history, feed_latency_ns=0, price_special_orders=True)
                estimate.assert_called_once_with(events, history, offsets=arr_screen.OFFSETS, tick=.001,
                                                 price_special_orders=True)
                quotes.assert_called_once_with(folder / "quote.parquet", 10)
                (folder / "trade.parquet").write_bytes(b"changed")
                bench.calibration_day(job)
                self.assertEqual(estimate.call_count, 2)
                path = folder/"trade.parquet"
                old = path.stat()
                path.write_bytes(b"mutated")
                os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
                bench.calibration_day(job)
                self.assertEqual(estimate.call_count, 3)
                args.arr_engine = "numba"
                args.fast_cache_dir = root / "fast"
                with (patch.object(bench.fast_engine, "prepare_fast_day"),
                      patch.object(bench.fast_engine, "load_fast_day"),
                      patch.object(bench.fast_arr, "estimate_day_arr_fast", return_value={"fast": True}) as fast):
                    self.assertEqual(bench.calibration_day(job)[2]["arr"], {"fast": True})
                    bench.calibration_day(job)
                    self.assertEqual(fast.call_count, 1)

    def test_pooled_and_daily_models_features_and_cache_roundtrip(self):
        daily = {}
        for i, prob in enumerate((.1, .3)):
            groups = dict(thin=dict(half_edge=.004, as_px_5s=.001, fill_prob=.75),
                          thick=dict(half_edge=.002, as_px_5s=.0015, fill_prob=.25))
            cell = dict(lam=.05, probe_count=4, fill_prob=prob, half_edge=.001,
                        as_px={1: 0, 5: .0005}, queue_regimes=groups)
            arr = dict(trading_seconds=60, ttl_s=15, probe_qty=arr_mc.order_qty(1.),
                       mean_mid=1., sigma_px=.0001, mean_half_spread_px=.0005,
                       eta=i, sign_ac1=-i, sig_noise_ratio=1., lock_1tick_ratio=.95,
                       offsets={d: {s: dict(cell, lam=.05 * math.exp(-d)) for s in "BS"}
                                for d in arr_screen.OFFSETS})
            daily[str(i)] = dict(arr=arr, mean_bid1_vol=100*(i+1), mean_vol_per_min=10*(i+1))
        qty = arr["probe_qty"]
        for model, count in (("legacy", 6), ("v2", 1.6)):
            row = bench.summarize_calibration_model("ETF", daily, model, n_paths=32, seed=7)
            options = {} if model == "legacy" else dict(ttl_s=15, fill_prob_buy=.2, fill_prob_sell=.2,
                                                       markov_buy=(.2, .2), markov_sell=(.2, .2))
            expected_mc = arr_mc.simulate_vectorized_mc(
                lam_buy=.05, lam_sell=.05, half_edge_buy=.001, half_edge_sell=.001,
                as_buy=.0005, as_sell=.0005, mid_px=1., qty=qty, trading_seconds=60,
                sigma_px=.0001, max_inventory_qty=5*qty, n_paths=32, seed=7, **options)
            for key in ("mean_pnl", "std_pnl", "sharpe", "p5_pnl", "p50_pnl", "p95_pnl", "mean_fills"):
                self.assertAlmostEqual(row["mc_" + key], expected_mc[key])
            self.assertAlmostEqual(row["blocked_ratio"], expected_mc["blocked_ratio"])
            for h, edge in ((1, .001), (5, .0005)):
                key = f"formula_pnl_{h}s"
                self.assertAlmostEqual(row[key], qty * count * (edge-.00006))
                for i, prob in enumerate((.1, .3)):
                    fills = 6 if model == "legacy" else 8*prob
                    self.assertAlmostEqual(row["daily"][str(i)][key], qty*fills*(edge-.00006))
            self.assertAlmostEqual(row["queue_net_edge_gap"], .0025)
            self.assertAlmostEqual(row["queue_fill_prob_gap"], .5)
            self.assertAlmostEqual(row["queue_depth_ratio"], 10.)
            self.assertAlmostEqual(row["mean_fill_prob"], .2)
            self.assertAlmostEqual(row["eta"], .5)
            self.assertAlmostEqual(row["buy"]["k"], 1.)
            self.assertEqual(json.loads(json.dumps(arr), object_pairs_hook=bench.numeric_keys), arr)
            bench.classify_calibration({"ETF": row}, daily, .5)
            self.assertEqual((row["tier"], row["top30_day_ratio"], row["top30_day_ratio_1s"]),
                             ("confirm_robust", 1., 1.))


if __name__ == "__main__":
    unittest.main()

