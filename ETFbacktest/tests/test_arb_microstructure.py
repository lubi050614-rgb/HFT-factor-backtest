"""Deterministic tests for venue clocks, hybrid depth and execution assumptions."""

from dataclasses import replace
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hft_platform.arb import (
    ArbLatencyConfig, ArbLatencyModel, ArbRiskGuard, ArbSession, AssetOrderIntent,
    BaseArbStrategy, BasketOrderIntent, CreationRedemptionEngine, FeeSchedule,
    HybridMatcher, LiveOrder, MarketEvent, MultiAssetPortfolio, PCFComponent,
    PCFSnapshot, QuoteBook, SubstituteFlag, load_basket_events, run_arb,
)
from tools.prepare_arb_basket import prepare_basket_day


ETF, SZ, SH = "159915.SZ", "300001.SZ", "600001.SH"
PCF = PCFSnapshot(ETF, "SZSE", "2026-09-01", 1000, D(0), D(0), D(1), D(3000), (
    PCFComponent(SZ, "SZSE", 200, SubstituteFlag.FORBID, False),
    PCFComponent(SH, "SSE", 100, SubstituteFlag.FORBID, True),
))
START = 20260901093000000


def quote(symbol=SZ, ts=100, qty=100, **kwargs):
    return QuoteBook(symbol, ts, ts + 10, ((D(10), qty),), ((D(11), qty),),
                     D(10), D(10), **kwargs)


def event(book):
    return MarketEvent(book.exch_ts, book.local_ts, book.symbol, "quote", book)


def order(oid=1, symbol=SZ, qty=100, side="BUY", price=11, tif="IOC"):
    return LiveOrder(oid, symbol, symbol == ETF, side, D(price), qty, tif=tif)


class TwoLegs(BaseArbStrategy):
    def on_market(self, ctx, event):
        if event.symbol == SH:
            return BasketOrderIntent(tuple(AssetOrderIntent(s, "BUY", 11, 300) for s in (SZ, SH)))


def session(model, **kwargs):
    return ArbSession([event(quote(SZ)), event(quote(SH))], PCF, MultiAssetPortfolio(10000),
                      CreationRedemptionEngine(), TwoLegs(), FeeSchedule(), ArbRiskGuard(),
                      latency_model=model, **kwargs).run()


class TestLatency(unittest.TestCase):
    def test_burst_and_venue_overrides(self):
        model = ArbLatencyModel(ArbLatencyConfig(
            exchange_entry_latency_ns={"SZSE": 2_000_000, "SSE": 18_000_000},
            exchange_resp_latency_ns={"SSE": 9}, basket_order_spacing_ns=50_000,
        ))
        self.assertEqual(model.entry_delay("SSE", burst_index=2), 18_100_000)
        self.assertEqual(model.cr_delay(ETF), 5_000_000)
        trades = session(model).trades_log
        self.assertEqual([(t["symbol"], t["arrival_ts"], t["ts"]) for t in trades],
                         [(SZ, 2_000_110, 4_000_110), (SH, 18_050_110, 18_050_119)])

    def test_jitter_tail_seed_and_global_state(self):
        config = ArbLatencyConfig(model="lognormal", seed=99, jitter_sigma=.6)
        state = np.random.get_state()
        a, b = ArbLatencyModel(config), ArbLatencyModel(config)
        samples = [a.entry_delay(SZ) for _ in range(4000)]
        self.assertEqual(samples, [b.entry_delay(SZ) for _ in samples])
        self.assertGreaterEqual(min(samples), 1_000_000)
        self.assertGreater(np.mean(samples), np.median(samples))
        self.assertGreater(np.percentile(samples, 99), 4_000_000)
        self.assertNotEqual(a.feed_delay(SH), config.feed_latency_ns)
        self.assertNotEqual(a.cr_delay(ETF), config.cr_latency_ns)
        after = np.random.get_state()
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])

    def test_reports_cannot_overtake_accept_or_partial(self):
        model = ArbLatencyModel(ArbLatencyConfig(entry_latency_ns=5))
        with patch.object(model, "resp_delay", side_effect=[50, 1, 0, 5, 10, 0]):
            s = session(model)
        for oid, times in ((1, [165, 165, 165]), (2, [120, 125, 125])):
            reports = [r for r in s.orders_log if r.order_id == oid][1:]
            self.assertEqual([r.status for r in reports], ["ACCEPTED", "PARTIAL_FILL", "CANCELLED"])
            self.assertEqual([r.ts for r in reports], times)
        self.assertFalse(s.working_orders)
        self.assertEqual(s.portfolio.cash_frozen_orders, 0)

    def test_lognormal_terminal_fill_keeps_exchange_sequence(self):
        model = ArbLatencyModel(ArbLatencyConfig(model="lognormal", jitter_sigma=1, seed=42))
        multi = replace(quote(SZ), asks=((D("10.50"), 100), (D(11), 200)))
        s = ArbSession([event(multi), event(quote(SH, qty=300))], PCF, MultiAssetPortfolio(10000),
                       CreationRedemptionEngine(), TwoLegs(), FeeSchedule(), ArbRiskGuard(),
                       latency_model=model).run()
        reports = [r for r in s.orders_log if r.symbol == SZ]
        self.assertEqual([r.status for r in reports],
                         ["PENDING_NEW", "ACCEPTED", "PARTIAL_FILL", "FILLED"])
        self.assertEqual([r.ts for r in reports], sorted(r.ts for r in reports))
        self.assertFalse(s.working_orders)

    def test_empirical_uses_completed_observations_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latency.npz"
            rows = np.array([(10, 12, 15), (16, 20, 21)],
                            dtype=[(k, "i8") for k in ("req_ts", "exch_ts", "resp_ts")])
            np.savez(path, data=rows)
            model = ArbLatencyModel(ArbLatencyConfig(
                model="empirical", latency_path=str(path), exchange_entry_latency_ns={"SSE": 7},
            ))
            self.assertEqual(model.entry_delay(SH, 14), 7)
            self.assertEqual((model.entry_delay(SH, 20), model.resp_delay(SH, 20)), (2, 3))
            self.assertEqual((model.entry_delay(SH, 21), model.resp_delay(SH, 21)), (4, 1))
            self.assertEqual(model.feed_delay(SH, 21), 1_000_000)
        with self.assertRaises(ValueError):
            ArbLatencyModel(ArbLatencyConfig(model="empirical"))


class TestL2(unittest.TestCase):
    def test_discount_per_level_and_lots(self):
        m = HybridMatcher(l2_sweep_fill_ratio=D(".5"))
        m.on_market_exchange(event(replace(quote(qty=301), asks=((D(11), 199), (D(12), 301)))))
        status, fills = m.on_order_arrival(order(qty=300, price=12), 110)
        self.assertEqual(status, "CANCELLED")
        self.assertEqual([(f.price, f.qty) for f in fills], [(11, 99), (12, 150)])
        _, fills = m.on_order_arrival(order(2, side="SELL", qty=200, price=10), 111)
        self.assertEqual([f.qty for f in fills], [150])
        for bad in (0, -1, D("1.01")):
            with self.assertRaises(ValueError):
                HybridMatcher(l2_sweep_fill_ratio=bad)

    def test_quote_age_boundary_and_release(self):
        m = HybridMatcher(max_quote_age_ns=10)
        m.on_market_exchange(event(quote()))
        self.assertEqual(m.on_order_arrival(order(), 110)[0], "FILLED")
        s = session(ArbLatencyModel(ArbLatencyConfig(entry_latency_ns=1)), max_quote_age_ns=10)
        self.assertEqual([r.reason for r in s.orders_log if r.status == "REJECTED"],
                         ["stale_quote", "stale_quote"])
        self.assertEqual(s.portfolio.cash_available, 10000)

    def test_vwap_splits_and_spends_each_side_once(self):
        for model in ("strict", "conservative", "power_prob_3"):
            with self.subTest(model=model):
                m = HybridMatcher(l2_queue_model=model)
                m.on_market_exchange(event(quote(acc_volume=50, trade_count=1, acc_amount=D(500))))
                for oid in range(3):
                    m.on_order_arrival(order(oid, price=10, tif="GTX"), 100)
                m.on_order_arrival(order(4, side="SELL", tif="GTX"), 100)
                # 250 at bid and 150 at ask, each behind 100 shares of public depth.
                fills = m.on_market_exchange(event(quote(
                    ts=120, acc_volume=450, trade_count=5, acc_amount=D(4650))))
                expected = [] if model == "strict" else [(0, 100), (1, 50), (4, 50)]
                self.assertEqual([(f.order_id, f.qty) for f in fills], expected)
                if model != "strict":
                    self.assertEqual(m.working[2].ahead, 50)

    def test_cancellation_attribution_excludes_trade_volume_and_own_orders(self):
        for model, expected in (("strict", 80), ("conservative", 80), ("power_prob_3", 60)):
            m = HybridMatcher(l2_queue_model=model)
            m.on_market_exchange(event(quote(acc_volume=0, trade_count=0)))
            for oid in (1, 2):
                m.on_order_arrival(order(oid, price=10, tif="GTX"), 100)
            m.on_market_exchange(event(quote(ts=110, qty=180, acc_volume=0, trade_count=0)))
            m.on_market_exchange(event(quote(ts=120, qty=120, acc_volume=20, trade_count=1)))
            self.assertEqual([o.ahead for o in m.working.values()], [expected, expected + 100])

    def test_one_sided_vwap_and_missing_amount(self):
        for amount, expected in ((D(2000), [100]), (None, []), (D(0), [])):
            m = HybridMatcher()
            old = replace(quote(acc_volume=0, trade_count=0, acc_amount=D(0)), asks=())
            m.on_market_exchange(event(old))
            m.on_order_arrival(order(price=10, tif="GTX"), 100)
            new = replace(old, exch_ts=120, acc_volume=200, trade_count=2, acc_amount=amount)
            self.assertEqual([f.qty for f in m.on_market_exchange(event(new))], expected)

    def test_impact_refresh_accumulation_and_expiry(self):
        m = HybridMatcher(impact_half_life_ns=10)
        m.on_market_exchange(event(quote(qty=500)))
        m.on_order_arrival(order(qty=200), 100)
        m.on_order_arrival(order(2), 110)
        m.on_market_exchange(event(quote(SH, ts=120, qty=500)))
        self.assertEqual(m.avail_asks[SH][11], 500)
        m.on_market_exchange(event(quote(ts=120, qty=500)))
        self.assertEqual(m.avail_asks[SZ][11], 400)
        self.assertEqual(m.avail_bids[SZ][10], 500)
        m.on_market_exchange(event(quote(ts=130, qty=20)))
        self.assertEqual(m.avail_asks[SZ][11], 0)
        m.on_market_exchange(event(quote(ts=230)))
        self.assertEqual(m.avail_asks[SZ][11], 100)
        self.assertFalse(m._impact)


class TestBasketData(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "20260901"
        self.folder.mkdir()
        (self.folder / "pcf.json").write_text(json.dumps(PCF.to_dict()), encoding="utf8")
        self.rows = [dict(ts=START, wind_code=s, bid_price_1=100000, ask_price_1=110000,
                          bid_volume_1=300, ask_volume_1=300, pre_close=100000,
                          acc_amount=1000, amount=100) for s in PCF.all_symbols()]
        self.write("basket_quotes", self.rows)

    def write(self, name, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.folder / f"{name}.parquet")

    def tape(self, prefix, symbols):
        orders, trades = [], []
        for s in symbols:
            for oid, side, px, ms in ((1, "B", 100000, 0), (2, "S", 110000, 0),
                                      (3, "B", 100000, 1), (4, "S", 100000, 1),
                                      (6, "S", 100000, 2)):
                orders.append(dict(wind_code=s, ts=START + ms, exchange_order_id=oid,
                                   order_type="0", order_code=side, price=px, volume=100))
            for tid, bid, ask, ms in ((5, 1, 4, 1), (7, 3, 6, 2)):
                trades.append(dict(wind_code=s, ts=START + ms, trade_id=tid, trade_code="0",
                                   bs_flag="S", price=100000, volume=100,
                                   bid_order_id=bid, ask_order_id=ask))
        self.write(prefix + "_order", orders)
        self.write(prefix + "_trade", trades)

    def test_multisymbol_fifo_reused_ids_and_l2_fallback(self):
        self.tape("etf", [ETF])
        self.tape("stock", [SZ])
        events = load_basket_events(self.folder, PCF, etf_mode="l3_fifo", l3_symbols=(SZ,),
                                    exchange_feed_latency_ns={"SZSE": 2_000_000, "SSE": 18_000_000})
        self.assertEqual([(e.exch_ts, e.symbol) for e in events],
                         sorted((e.exch_ts, e.symbol) for e in events))
        self.assertEqual([(e.kind, e.symbol) for e in events[:5]],
                         [("l3_raw", ETF), ("l3_book", ETF), ("l3_raw", SZ), ("l3_book", SZ),
                          ("quote", SH)])
        for e in events:
            self.assertEqual(e.local_ts - e.exch_ts, 18_000_000 if e.symbol == SH else 2_000_000)
        m = HybridMatcher(ETF, "l3_fifo", l3_symbols={SZ}, max_quote_age_ns=1)
        for e in events[:5]:
            m.on_market_exchange(e)
        self.assertIs(m.history, m.histories[ETF])
        self.assertIsNot(m.history, m.histories[SZ])
        self.assertNotIn(SH, m.histories)
        for i, symbol in enumerate((ETF, SZ)):
            ts = events[0].exch_ts + 10
            self.assertEqual(m.on_order_arrival(order(i, symbol), ts)[0], "FILLED")
            self.assertEqual(m.on_order_arrival(order(i+2, symbol, price=10, tif="GTX"), ts)[0],
                             "ACCEPTED")
        fills = [f for e in events[5:] for f in m.on_market_exchange(e)]
        self.assertEqual([(f.symbol, f.order_id, f.ts - events[0].exch_ts) for f in fills],
                         [(ETF, 2, 2_000_000), (SZ, 3, 2_000_000)])

    def test_legacy_combined_tape_and_amount_units(self):
        self.tape("etf", [ETF, SZ])
        self.write("basket_quotes", self.rows + [dict(self.rows[-1], ts=START+1, acc_amount=None)])
        events = load_basket_events(self.folder, PCF, l3_symbols=(SZ,))
        self.assertEqual({e.symbol for e in events if e.kind == "l3_raw"}, {SZ})
        self.assertEqual([e.payload.acc_amount for e in events if e.symbol == SH],
                         [D(1000), D(1100)])

    def test_jitter_preserves_feed_order_and_is_independent_of_iopv(self):
        self.tape("etf", [ETF])
        self.write("basket_quotes", [dict(r, iopv=10000) for r in self.rows])
        config = ArbLatencyConfig(model="lognormal", jitter_sigma=1, feed_latency_ns=50_000_000)
        snapshots = []
        a, b = ArbLatencyModel(config), ArbLatencyModel(config)
        events = load_basket_events(self.folder, PCF, etf_mode="l3_fifo", latency_model=a,
                                    iopv_snapshots=snapshots)
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(events, load_basket_events(self.folder, PCF, etf_mode="l3_fifo",
                                                    latency_model=b))
        self.assertEqual(a.entry_delay(SZ), ArbLatencyModel(config).entry_delay(SZ))
        times = [e.local_ts for e in events if e.symbol == ETF]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(e.local_ts == e.payload.local_ts for e in events if e.kind != "l3_raw"))

    def test_top_n_market_value_and_rerun(self):
        self.tape("raw", [ETF, SZ, SH])
        for kind in ("order", "trade"):
            (self.folder / f"raw_{kind}.parquet").rename(self.folder / f"{kind}.parquet")
        self.rows[-1]["pre_close"] = 300000
        self.write("quote", self.rows)
        out = self.root / "prepared"
        with patch("tools.prepare_arb_basket.load_pcf", return_value=PCF):
            manifest = prepare_basket_day(ETF, PCF.trade_date, self.root, out_dir=out, l3_top_n=1)
            self.assertEqual(manifest["l3_stock_symbols"], [SH])
            root = out / ETF / "20260901"
            for kind in ("order", "trade"):
                table = pq.read_table(root / f"stock_{kind}.parquet")
                self.assertEqual(set(table["wind_code"].to_pylist()), {SH})
            self.write("quote", [dict(r, pre_close=None) for r in self.rows])
            manifest = prepare_basket_day(ETF, PCF.trade_date, self.root, out_dir=out, l3_top_n=1)
            self.assertEqual(manifest["l3_stock_symbols"], [SZ])
            prepare_basket_day(ETF, PCF.trade_date, self.root, out_dir=out)
            self.assertFalse(list(root.glob("stock_*.parquet")))

    def test_yaml_drives_arrivals_depth_reports_and_age_limit(self):
        self.tape("stock", [SZ])
        cfg = dict(
            data=dict(etf_symbol=ETF, dates=[PCF.trade_date], basket_dir_template="{ymd}",
                      l3_symbols=[SZ], exchange_feed_latency_ns={"SZSE": 2, "SSE": 18}),
            strategy=dict(entry_point=f"{__name__}:TwoLegs"),
            execution=dict(latency_model="lognormal", jitter_sigma=0, jitter_min_ratio=.6,
                           exchange_entry_latency_ns={"SZSE": 20, "SSE": 180},
                           exchange_resp_latency_ns={"SZSE": 10, "SSE": 15},
                           basket_order_spacing_ns=5, l2_sweep_fill_ratio=".5",
                           l2_queue_model="power_prob_3", impact_half_life_ns=10,
                           max_quote_age_ns=203),
            output=dict(dir="runs"),
        )
        path = self.root / "run.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        output = run_arb(path)
        trades = pq.read_table(output / "trades.parquet").to_pylist()
        start = load_basket_events(self.folder, PCF)[0].exch_ts
        self.assertEqual([(t["symbol"], t["qty"], t["arrival_ts"] - start, t["ts"] - start)
                          for t in trades], [(SZ, 100, 38, 48), (SH, 150, 203, 218)])
        cfg["execution"]["max_quote_age_ns"] = 202
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        orders = pq.read_table(run_arb(path) / "orders.parquet").to_pylist()
        self.assertEqual([(r["symbol"], r["reason"]) for r in orders if r["status"] == "REJECTED"],
                         [(SH, "stale_quote")])


if __name__ == "__main__":
    unittest.main()
