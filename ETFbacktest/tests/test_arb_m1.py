"""Acceptance tests for basket data, position eligibility and settlement accounting."""

from copy import deepcopy
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.arb import (
    CreationRedemptionEngine, FeeSchedule, MultiAssetPortfolio, PCFComponent, PCFSnapshot,
    PositionBuckets, SubstituteFlag, calc_price_limits, infer_price_limit_ratio, load_pcf,
    symbol_exchange, to_rq_code, to_wind_code,
)
from tools.prepare_arb_basket import prepare_basket_day

ROOT = Path(__file__).resolve().parents[1]
CASH = "etf_cash_components_2026.parquet"
COMP = "etf_components_2026.parquet"
META = "instrument_stock_2026.parquet"
ETF, A, B, X = "159915.SZ", "300001.SZ", "000001.SZ", "600000.SH"
DAY = "2026-09-01"
FEES = FeeSchedule()
PRICES = {ETF: D("2.05"), A: D(10), B: D(20), X: D(20)}
LOCAL = PCFComponent(A, "SZSE", 10, SubstituteFlag.FORBID, False)
OPTIONAL = PCFComponent(B, "SZSE", 5, SubstituteFlag.ALLOW, False, D("0.1"))
REMOTE = replace(OPTIONAL, symbol=X, exchange="SSE", is_cross_market=True)
MUST = PCFComponent("000002.SZ", "SZSE", 0, SubstituteFlag.MUST, False, D(0), D(3), D(3))
SINGLE = PCFSnapshot(ETF, "SZSE", DAY, 100, D(2), D(3), D("0.5"), D(205),
                     (LOCAL, OPTIONAL, MUST))
CROSS = replace(SINGLE, components=(LOCAL, REMOTE, MUST))


class TestPCF(unittest.TestCase):
    def test_codes_and_limits(self):
        for wind, rq, exchange in [(ETF, "159915.XSHE", "SZSE"), (X, "600000.XSHG", "SSE")]:
            for code in (wind, rq):
                self.assertEqual(to_wind_code(code), wind)
                self.assertEqual(to_rq_code(code), rq)
                self.assertEqual(symbol_exchange(code), exchange)
        self.assertEqual(symbol_exchange("159900"), "")
        for code in ("300001", "301002.SZ", "688001", "689003.SH"):
            self.assertEqual(infer_price_limit_ratio(code), D("0.20"))
        for board in ("ChiNext", "GEM", "STAR Market", "KSH"):
            self.assertEqual(infer_price_limit_ratio(B, board), D("0.20"))
        for special in ("ST", "*ST", "StarST"):
            self.assertEqual(infer_price_limit_ratio(A, special_type=special), D("0.05"))
        self.assertEqual(infer_price_limit_ratio(X), D("0.10"))
        self.assertEqual(infer_price_limit_ratio("920001.BJ"), D("0.30"))
        self.assertEqual(calc_price_limits(D("10.05"), D(".1")), (D("9.05"), D("11.06")))
        self.assertEqual(calc_price_limits(D("10.10"), D(".05")), (D("9.60"), D("10.61")))

    @unittest.skipUnless((ROOT / "data/pcf" / COMP).exists(), "Local PCF data unavailable")
    def test_real_baskets(self):
        pcf_dir = ROOT / "data/pcf"
        meta = ROOT / "data/meta" / META
        for code, count, unit in [(ETF, 100, 1000000), ("510300.SH", 300, 900000),
                                  ("159919.XSHE", 300, 900000)]:
            with self.subTest(code=code):
                p = load_pcf(code, "20260901", pcf_dir / CASH, pcf_dir / COMP,
                             meta if meta.exists() else None)
                self.assertEqual((p.trade_date, p.unit_shares), (DAY, unit))
                self.assertEqual(len(p.component_map()), count)
                self.assertEqual(p.is_cross_market_etf(), code != ETF)
                self.assertEqual(PCFSnapshot.from_dict(json.loads(json.dumps(p.to_dict()))), p)
                self.assertEqual(p.all_symbols()[0], to_wind_code(code))
                self.assertNotIn("159900", p.all_symbols())
                if code == "159919.XSHE":
                    self.assertNotIn("159900", p.component_map())
                    self.assertEqual(p.summary_cash_row["stock_code"], "159900")
                    self.assertEqual(p.summary_cash_row["fixed_cash_substitute"], D("2931506.6"))
                    self.assertTrue(p.component_map()[X].is_cross_market)


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.p = MultiAssetPortfolio(10000)

    def test_stock_eligibility_and_fee_breakdown(self):
        p = self.p
        p.apply_fill(A, False, "BUY", 10, 100, FEES)
        bucket = p.get_bucket(A)
        self.assertEqual((bucket.sellable(False), bucket.creatable_stock()), (0, 100))
        self.assertFalse(p.reserve_order("no", A, False, "SELL", 10, 1, FEES))
        with self.assertRaises(ValueError):
            p.apply_fill(A, False, "SELL", 10, 1, FEES)
        bucket.redeemed_today = 50
        p.seed_position(A, 60)
        value, fee = p.apply_fill(A, False, "SELL", 10, 100, FEES)
        self.assertEqual(value, D(1000))
        self.assertEqual(fee, dict(commission=D(".1"), stamp_duty=D(".5"),
                                   transfer_fee=D(".01"), total=D(".61")))
        self.assertEqual(bucket, PositionBuckets(bought_today=100, redeemed_today=10))
        self.assertEqual(p.cash_available, D("9999.28"))
        p.rollover_day()
        self.assertEqual(bucket, PositionBuckets(yd=110))
        p.check_invariants()

    def test_etf_eligibility_and_rollover(self):
        p = self.p
        p.apply_fill(ETF, True, "BUY", 2, 100, FEES)
        bucket = p.get_bucket(ETF)
        self.assertEqual((bucket.sellable(True), bucket.redeemable_etf()), (0, 100))
        bucket.created_today = 150
        self.assertEqual((bucket.sellable(True), bucket.redeemable_etf(True)), (150, 250))
        _, fee = p.apply_fill(ETF, True, "SELL", 2, 100, FEES)
        self.assertEqual(fee["total"], D(".012"))
        self.assertEqual(fee["stamp_duty"], 0)
        self.assertEqual(bucket.created_today, 50)
        p.apply_fill(ETF, True, "SELL", 2, 60, FEES, t_plus=0)
        self.assertEqual(bucket.bought_today, 90)
        bucket.created_today += 10
        p.rollover_day()
        self.assertEqual(bucket, PositionBuckets(yd=100))
        self.assertEqual(p.trade_count, 3)

    def test_partial_execution_and_release(self):
        p = self.p
        self.assertFalse(p.reserve_order("huge", A, False, "BUY", 10, 1000, FEES))
        self.assertTrue(p.reserve_order("buy", A, False, "BUY", 10, 100, FEES))
        self.assertFalse(p.reserve_order("buy", A, False, "BUY", 10, 1, FEES))
        self.assertEqual(p.total_cash(), p.initial_cash)
        with self.assertRaises(ValueError):
            p.apply_fill(B, False, "BUY", 10, 30, FEES, order_id="buy")
        p.apply_fill(A, False, "BUY", 9, 40, FEES, order_id="buy")
        self.assertEqual(p.cash_frozen_orders, D("600.066"))
        self.assertEqual(p.total_cash(), D("9639.9604"))
        p.release_order("buy")
        p.release_order("buy")
        self.assertEqual(p.cash_available, p.total_cash())
        p.rollover_day()
        self.assertTrue(p.reserve_order("sell", A, False, "SELL", 10, 30, FEES))
        self.assertFalse(p.reserve_order("sell2", A, False, "SELL", 10, 11, FEES))
        p.apply_fill(A, False, "SELL", 10, 15, FEES, order_id="sell")
        with self.assertRaises(ValueError):
            p.apply_fill(A, False, "SELL", 10, 11, FEES)
        p.release_order("sell")
        p.apply_fill(A, False, "SELL", 10, 25, FEES)
        self.assertEqual(p.get_bucket(A).total(), 0)
        p.check_invariants()

    def test_minimum_commission_once_per_order(self):
        p = MultiAssetPortfolio("1005.01")
        f = FeeSchedule(stock_min_commission=D(5))
        self.assertTrue(p.reserve_order(1, A, False, "BUY", 10, 100, f))
        for qty in (20, 30, 50):
            p.apply_fill(A, False, "BUY", 10, qty, f, order_id=1)
            p.check_invariants()
        self.assertEqual(p.cash_available, 0)
        self.assertEqual(p.fees["commission"], 5)
        self.assertEqual(p.cash_frozen_orders, 0)

    def test_mixed_t_plus_reservations(self):
        p = self.p
        p.seed_position(ETF, 100)
        p.apply_fill(ETF, True, "BUY", 2, 100, FEES)
        self.assertTrue(p.reserve_order("older", ETF, True, "SELL", 2, 100, FEES))
        self.assertTrue(p.reserve_order("today", ETF, True, "SELL", 2, 100, FEES, t_plus=0))
        p.apply_fill(ETF, True, "SELL", 2, 100, FEES, order_id="today")
        self.assertEqual(p.get_bucket(ETF), PositionBuckets(yd=100))
        p.apply_fill(ETF, True, "SELL", 2, 100, FEES, order_id="older")
        self.assertEqual(p.get_bucket(ETF).total(), 0)
        p.check_invariants()


class TestCR(unittest.TestCase):
    def setUp(self):
        self.engine = CreationRedemptionEngine()
        self.p = MultiAssetPortfolio(10000)

    def rejected(self, reason, action, *args, **kwargs):
        before = deepcopy(vars(self.p))
        event = action(self.p, *args, **kwargs)
        self.assertEqual((event.status, event.reason), ("REJECTED", reason))
        self.assertEqual(vars(self.p), before)

    def test_atomic_rejections(self):
        create = self.engine.create
        self.rejected("invalid_baskets", create, SINGLE, 0, {}, 1, FEES)
        self.rejected("invalid_baskets", self.engine.redeem, SINGLE, -1, {}, 1, FEES)
        self.rejected("insufficient_forbidden_stock", create, SINGLE, 1, PRICES, 1, FEES)
        self.p.seed_position(A, 10)
        self.rejected("cash_sub_disabled", create, SINGLE, 1, PRICES, 1, FEES, False)
        self.rejected("missing_ref_price", create, SINGLE, 1, {}, 1, FEES)
        self.rejected("max_cash_ratio_exceeded", create, replace(SINGLE, max_cash_ratio=D(".4")),
                      1, PRICES, 1, FEES)
        self.p.cash_available = D(114)
        self.rejected("insufficient_cash", create, SINGLE, 1, PRICES, 1, FEES)
        self.p.seed_position(ETF, 100)
        negative = replace(SINGLE, est_cash_component=D(-120))
        self.rejected("insufficient_cash", self.engine.redeem, negative, 1, PRICES, 1, FEES)
        self.rejected("missing_ref_price", self.engine.redeem, CROSS, 1, {}, 1, FEES)

    def test_open_sell_orders_block_delivery(self):
        p = self.p
        p.seed_position(A, 10)
        p.seed_position(ETF, 100)
        for symbol in (A, ETF):
            self.assertTrue(p.reserve_order(symbol, symbol, symbol == ETF, "SELL", 1, 1, FEES))
        self.rejected("insufficient_forbidden_stock", self.engine.create, SINGLE, 1, PRICES, 1, FEES)
        self.rejected("insufficient_redeemable_etf", self.engine.redeem, SINGLE, 1, PRICES, 1, FEES)
        p.release_order(A)
        p.release_order(ETF)
        self.assertEqual(self.engine.create(p, SINGLE, 1, PRICES, 1, FEES).status, "ACCEPTED")

    def test_physical_round_trip(self):
        p, engine = self.p, self.engine
        p.apply_fill(A, False, "BUY", 10, 10, FEES)
        p.apply_fill(B, False, "BUY", 20, 5, FEES)
        event = engine.create(p, SINGLE, 1, {}, 1, FEES)
        self.assertEqual(event.status, "ACCEPTED")
        self.assertEqual(event.physical_deliveries, {A: 10, B: 5})
        self.assertEqual(event.sub_deposit_frozen, 0)
        self.assertEqual(p.get_bucket(ETF).sellable(True), 100)
        self.rejected("insufficient_redeemable_etf", engine.redeem, SINGLE, 1, {}, 2, FEES)
        p.apply_fill(ETF, True, "SELL", "2.05", 100, FEES)
        self.assertEqual(p.pending_net_value(), -5)
        engine.apply_pcf(p, replace(SINGLE, trade_date="2026-09-02", pre_date=DAY))
        self.assertEqual(p.pending_net_value(), -6)
        before = p.total_equity(PRICES)
        fixed, = engine.settle_end_of_day(p, SINGLE, {}, "20260902")
        self.assertEqual((fixed.kind, fixed.cash_delta), ("FIXED_SUB", 0))
        settled = engine.settle_end_of_day(p, SINGLE, {}, "20260903")
        self.assertEqual([r.cash_delta for r in settled], [-1])
        self.assertEqual(before, p.total_equity(PRICES))
        self.assertEqual(p.cash_available, p.initial_cash - 1 - sum(p.fees.values()))
        p.check_invariants()

    def test_all_physical_negative_cash_and_weekend(self):
        p, engine = self.p, self.engine
        pcf = replace(SINGLE, trade_date="2026-09-04", components=(LOCAL, OPTIONAL),
                      est_cash_component=D(-2), actual_cash_component=D(-3))
        p.seed_position(A, 10)
        p.seed_position(B, 5)
        event = engine.create(p, pcf, 1, {}, 1, FEES, allow_cash_sub=False)
        self.assertEqual(event.status, "ACCEPTED")
        self.assertEqual(event.cash_substitutions, {})
        self.assertEqual(p.cash_available, p.initial_cash)
        self.assertEqual(p.pending_net_value(), 2)
        self.assertEqual(engine.settle_end_of_day(p, pcf, {}, "20260906"), [])
        engine.apply_pcf(p, replace(pcf, trade_date="2026-09-07", pre_date=pcf.trade_date))
        self.assertEqual(engine.settle_end_of_day(p, pcf, {}, "20260907"), [])
        paid, = engine.settle_end_of_day(p, pcf, {}, "20260908")
        self.assertEqual((paid.cash_delta, paid.pnl), (3, 1))
        self.assertEqual(p.cash_available, p.initial_cash + 3)

    def test_cross_market_forces_cash_even_with_stock(self):
        p = self.p
        p.seed_position(A, 10)
        p.seed_position(X, 5)
        pcf = replace(CROSS, max_cash_ratio=D(".4"))
        self.rejected("max_cash_ratio_exceeded", self.engine.create, pcf, 1, PRICES, 1, FEES)
        engine = CreationRedemptionEngine(max_cash_ratio_enforce=False)
        event = engine.create(p, pcf, 1, PRICES, 1, FEES)
        self.assertEqual(event.status, "ACCEPTED")
        self.assertEqual(p.get_bucket(X).yd, 5)
        self.assertEqual(event.cash_sub_ratio, D(100) / 205)
        self.assertEqual(event.sub_deposit_frozen, D(110))

    def test_partial_substitution_fallback_multiple_baskets(self):
        p, engine = self.p, self.engine
        p.seed_position(A, 20)
        p.seed_position(B, 2)
        p.get_bucket(B).bought_today = 1
        pcf = replace(SINGLE, components=(LOCAL, replace(OPTIONAL, fixed_create_cash=D(100)), MUST),
                      nav_per_basket=D(0))
        event = engine.create(p, pcf, 2, {A: D(10)}, 1, FEES, next_settle_date="20260904")
        self.assertEqual(event.physical_deliveries, {A: 20, B: 3})
        self.assertEqual(event.cash_sub_ratio, D(140) / 406)
        self.assertEqual(event.sub_deposit_frozen, 154)
        self.assertEqual(p.cash_available, 9836)
        self.assertEqual(p.get_bucket(ETF).created_today, 200)
        self.assertEqual(p.pending_net_value(), -150)
        engine.apply_pcf(p, replace(pcf, trade_date="2026-09-02", pre_date=DAY))
        self.assertEqual(p.pending_net_value({B: D(21)}), -159)
        self.assertEqual(engine.settle_end_of_day(p, pcf, {}, "2026-09-03"), [])
        with self.assertRaises(ValueError):
            engine.confirm_substitution(p, event.cr_id, B, -1, "20260903", "20260904")
        self.assertFalse(any(s.settled for s in p.pending_settlements))
        engine.confirm_substitution(p, event.cr_id, B, 147, "20260904", "20260904")
        before = p.total_equity({**PRICES, B: D(21)})
        results = engine.settle_end_of_day(p, pcf, {B: D(21)}, "20260904")
        self.assertEqual({r.kind: r.cash_delta for r in results},
                         {"CREATE_CASH_SUB": 7, "CASH_COMPONENT_DIFF": -2, "FIXED_SUB": 0, "SUB_ADVANCE": 0})
        self.assertEqual(p.total_equity(PRICES), before)
        self.assertEqual(p.realized_settlement_pnl, -9)
        self.assertEqual(p.cash_frozen_sub_deposit, 0)

    def test_cross_market_full_reconciliation(self):
        p, engine = self.p, self.engine
        fees = FeeSchedule(create_fee_rate=D(".001"), redeem_fee_rate=D(".002"), cr_fixed_fee=D(1))
        p.apply_fill(A, False, "BUY", 10, 10, fees)
        p.apply_fill(ETF, True, "BUY", "2.05", 100, fees)
        create = engine.create(p, CROSS, 1, PRICES, 1, fees)
        self.assertEqual(create.status, "ACCEPTED")
        self.assertEqual(create.physical_deliveries, {A: 10})
        self.assertEqual(create.cr_fee, D("1.205"))
        self.assertEqual(p.cash_frozen_sub_deposit, D(110))
        self.assertEqual(p.pending_net_value(PRICES), -105)
        redeem = engine.redeem(p, CROSS, 1, PRICES, 2, fees)
        self.assertEqual(redeem.status, "ACCEPTED")
        self.assertEqual(redeem.cr_fee, D("1.410"))
        self.assertEqual(redeem.physical_deliveries, {A: 10})
        self.assertEqual(p.get_bucket(ETF), PositionBuckets(created_today=100))
        self.assertEqual(p.get_bucket(A), PositionBuckets(redeemed_today=10))
        self.assertNotIn(X, p.positions)
        self.assertEqual(p.pending_net_value(), 0)
        p.apply_fill(A, False, "SELL", 10, 10, fees)
        p.apply_fill(ETF, True, "SELL", "2.05", 100, fees)
        self.assertEqual(p.fees["stamp_duty"], D(".05"))
        self.assertEqual(p.total_equity(PRICES), p.initial_cash - sum(p.fees.values()))
        engine.apply_pcf(p, replace(CROSS, trade_date="2026-09-02", pre_date=DAY))
        self.assertEqual(engine.settle_end_of_day(p, CROSS, PRICES, "20260902"), [])
        engine.confirm_substitution(p, create.cr_id, X, "105.105", "20260903", "20260903")
        engine.confirm_substitution(p, redeem.cr_id, X, "104.895", "20260903", "20260903")
        results = engine.settle_end_of_day(p, CROSS, {}, "20260903")
        self.assertCountEqual([(r.kind, r.cash_delta, r.pnl) for r in results], [
            ("CASH_COMPONENT_DIFF", -1, -1), ("CASH_COMPONENT_DIFF", 3, 1),
            ("FIXED_SUB", 0, 0), ("FIXED_SUB", 3, 0), ("SUB_ADVANCE", 0, 0),
            ("CREATE_CASH_SUB", D("4.895"), D("-5.105")),
            ("REDEEM_CASH_SUB", D("104.895"), D("4.895")),
        ])
        self.assertEqual(p.realized_settlement_pnl, D("-.210"))
        self.assertEqual(p.cr_count, 2)
        self.assertEqual(p.cash_frozen_sub_deposit, 0)
        self.assertEqual(p.pending_net_value(), 0)
        self.assertEqual(engine.settle_end_of_day(p, CROSS, PRICES, "20260904"), [])
        holdings = sum(b.total() * PRICES[s] for s, b in p.positions.items())
        self.assertEqual(p.cash_available + holdings,
                         p.initial_cash + p.realized_settlement_pnl - sum(p.fees.values()))
        p.check_invariants()

    def test_cross_market_physical_override_and_created_redemption(self):
        p = self.p
        engine = CreationRedemptionEngine(cross_market_create_cash=False,
                                          cross_market_redeem_cash=False,
                                          allow_created_etf_redeem=True)
        p.seed_position(A, 10)
        p.seed_position(X, 5)
        pcf = replace(CROSS, actual_cash_component=D(2))
        self.assertEqual(engine.create(p, pcf, 1, {}, 1, FEES).physical_deliveries, {A: 10, X: 5})
        self.assertEqual(engine.redeem(p, pcf, 1, {}, 2, FEES).status, "ACCEPTED")
        self.assertEqual(p.get_bucket(X).redeemed_today, 5)
        self.assertEqual([i.status for i in p.pending_settlements], ["ESTIMATED", "CLEARED"] * 2)
        self.assertEqual(p.cash_available, p.initial_cash - 5)
        self.assertEqual(p.total_cash(), p.initial_cash)


class TestBasketETL(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "20260901"
        self.raw.mkdir()
        self.out = self.root / "out"
        self.day_dir = self.out / ETF / "20260901"
        self.ids = dict(trade_date=date.fromisoformat(DAY), order_book_id=to_rq_code(ETF))
        header = dict(self.ids, cash_component=3., est_cash_component=2., max_cash_ratio=.5,
                      nav_per_basket=205., unit_subscribe_redeem=100)
        pq.write_table(pa.Table.from_pylist([header, dict(header, order_book_id="510300.XSHG")]),
                       self.root / CASH)
        self.stock = dict(self.ids, stock_code=to_rq_code(A), stock_amount=10, cash_substitute="禁止",
                          cash_substitute_proportion=float("nan"), fixed_cash_substitute=float("nan"),
                          redeem_cash_substitute=None)
        self.summary = dict(self.stock, stock_code="159900", stock_amount=0, cash_substitute="必须",
                            fixed_cash_substitute=100., redeem_cash_substitute=90.)
        rows = [self.stock, self.summary, dict(self.stock, stock_code=to_rq_code(X),
                                               cash_substitute="沪市退补", stock_amount=5),
                dict(self.stock, stock_code=to_rq_code(B), trade_date=date(2026, 9, 2))]
        pq.write_table(pa.Table.from_pylist(rows), self.root / COMP)
        pq.write_table(pa.table({"order_book_id": [to_rq_code(A)], "board_type": ["GEM"],
                                 "special_type": ["*ST"]}), self.root / META)
        for kind in ("quote", "trade", "order"):
            codes = [B, B, ETF, A, ETF, B] if kind == "quote" else [X, A, ETF, B, B, B]
            pq.write_table(pa.table({"wind_code": codes, "seq": list(range(len(codes)))}),
                           self.raw / f"{kind}.parquet", row_group_size=2,
                           write_statistics=kind != "trade")

    def prepare(self, **options):
        return prepare_basket_day(to_rq_code(ETF), DAY, self.root, self.root, self.root, self.out,
                                  **options)

    def test_streaming_extract_default(self):
        manifest = self.prepare()
        self.assertEqual(json.loads((self.day_dir / "manifest.json").read_text("utf-8")), manifest)
        self.assertEqual(manifest["row_counts"], dict(quote=3, trade=1, order=1))
        self.assertEqual(manifest["component_coverage"], .5)
        self.assertEqual(manifest["missing_quote_symbols"], [X])
        data = json.loads((self.day_dir / "pcf.json").read_text("utf-8"))
        p = PCFSnapshot.from_dict(data)
        self.assertIsNone(p.pre_date)
        self.assertEqual(p.all_symbols(), [ETF, A, X])
        self.assertEqual(p.component_map()[A].limit_ratio, D(".20"))
        self.assertEqual(infer_price_limit_ratio(B,"","ST",date(2026,7,3)),D(".05"))
        self.assertEqual(infer_price_limit_ratio(B,"","ST",date(2026,7,6)),D(".10"))
        self.assertEqual(p.component_map()[X].premium_ratio, 0)
        self.assertEqual(p.component_map()[X].fixed_create_cash, 0)
        self.assertEqual(p.component_map()[X].fixed_redeem_cash, 0)
        self.assertEqual(p.component_map()[X].substitute_flag, SubstituteFlag.ALLOW)
        quotes = pq.read_table(self.day_dir / "basket_quotes.parquet")
        self.assertEqual(quotes["seq"].to_pylist(), [2, 3, 4])
        for kind in ("order", "trade"):
            table = pq.read_table(self.day_dir / f"etf_{kind}.parquet")
            self.assertEqual(table["wind_code"].to_pylist(), [ETF])

    def test_publication_dates_and_unreported_actual(self):
        path = self.root / CASH
        header = pq.read_table(path).to_pylist()[0]
        header.update(pre_date=date(2026, 8, 31), cash_component=float("nan"))
        pq.write_table(pa.Table.from_pylist([header]), path)
        self.prepare()
        data = json.loads((self.day_dir / "pcf.json").read_text("utf-8"))
        self.assertEqual(data["pre_date"], "2026-08-31")
        self.assertIsNone(data["actual_cash_component"])
        header.update(date="2026-09-02")
        pq.write_table(pa.Table.from_pylist([header]), path)
        with self.assertRaisesRegex(ValueError, "publication date"):
            self.prepare()

    def test_l3_options(self):
        self.assertEqual(self.prepare(include_l3_etf=False)["row_counts"], {"quote": 3})
        self.assertFalse((self.day_dir / "etf_order.parquet").exists())
        manifest = self.prepare(include_l3_stocks=True)
        self.assertEqual(manifest["row_counts"], dict(quote=3, trade=3, order=3))
        for kind in ("order", "trade"):
            table = pq.read_table(self.day_dir / f"etf_{kind}.parquet")
            self.assertEqual(table["wind_code"].to_pylist(), [X, A, ETF])
        self.prepare(include_l3_etf=False)
        self.assertFalse((self.day_dir / "etf_order.parquet").exists())
        self.assertFalse((self.day_dir / "etf_trade.parquet").exists())

    def test_summary_only_cash_booked_once(self):
        pq.write_table(pa.Table.from_pylist([self.summary]), self.root / COMP)
        pcf = load_pcf(ETF, DAY, self.root / CASH, self.root / COMP)
        self.assertEqual(pcf.all_symbols(), [ETF])
        p = MultiAssetPortfolio(1000)
        event = CreationRedemptionEngine().create(p, pcf, 1, {}, 1, FEES)
        self.assertEqual(event.status, "ACCEPTED")
        self.assertEqual(p.cash_available, 898)
        self.assertEqual(p.cash_frozen_sub_deposit, 0)


if __name__ == "__main__":
    unittest.main()
