"""Self-contained M2 exchange, local clock and arbitrage acceptance tests."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.arb import (
    ArbRiskConfig, ArbRiskGuard, ArbSession, AssetOrderIntent, BaseArbStrategy,
    BasketOrderIntent, CancelOrder, CreateIntent, CreationRedemptionEngine, FeeSchedule,
    HybridMatcher, LiveOrder, MarketEvent, MarketView, MultiAssetPortfolio,
    PCFComponent, PCFSnapshot, QuoteBook, RedeemIntent, SubstituteFlag, load_basket_events,
)

ETF, A, B = "159915.SZ", "300001.SZ", "300002.SZ"
STOCK = PCFComponent(A, "SZSE", 100, SubstituteFlag.FORBID, False, limit_ratio=D(".20"))
OPTION = PCFComponent(B, "SZSE", 100, SubstituteFlag.ALLOW, False, D(".1"))
PCF = PCFSnapshot(ETF, "SZSE", "2026-09-01", 1000, D(2), D(3), D(".8"), D(3000),
                  (STOCK, OPTION))
SINGLE = replace(PCF, components=(STOCK,), nav_per_basket=D(1000))
FEES = FeeSchedule()


def quote(symbol=A, bid="9.99", ask="10.01", ts=100, delay=10, qty=100, **kwargs):
    return QuoteBook(symbol, ts, ts + delay, ((D(bid), qty),) if bid else (),
                     ((D(ask), qty),) if ask else (), D(bid or ask or 0), D(10), **kwargs)


def event(book):
    return MarketEvent(book.exch_ts, book.local_ts, book.symbol, "quote", book)


def live(oid=1, side="BUY", price="10.01", qty=100, tif="IOC", symbol=A):
    return LiveOrder(oid, symbol, symbol == ETF, side, D(price), qty, tif=tif)


def run_day(strategy, books, pcf=SINGLE, portfolio=None, risk=None, **kwargs):
    return ArbSession([event(b) for b in books], pcf, portfolio or MultiAssetPortfolio(10000),
                      CreationRedemptionEngine(single_market_settlement_days=0),
                      strategy, FEES, risk or ArbRiskGuard(), entry_latency_ns=5,
                      resp_latency_ns=8, cr_latency_ns=12, equity_grid_ns=5, **kwargs).run()


class TestMarketView(unittest.TestCase):
    def test_marks_iopv_and_cash_substitution(self):
        v = MarketView()
        must = PCFComponent("M", "SZSE", 0, SubstituteFlag.MUST, False,
                            fixed_create_cash=D(4), fixed_redeem_cash=D(5))
        pcf = replace(PCF, components=(*PCF.components, must))
        v.update(replace(quote(), asks=((D("10.01"), 60), (D("10.02"), 50))))
        self.assertIsNone(v.calc_iopv(pcf))
        v.update(quote(B, "20", None, limit_up=D(20)))
        self.assertTrue(v.get(B).is_limit_up)
        self.assertEqual(v.marks(), {A: D(10), B: D(20)})
        self.assertEqual(v.calc_iopv(pcf), D("3.006000"))
        result = v.estimate_basket_execution(pcf, "BUY", 1, FEES)
        self.assertTrue(result.executable)
        self.assertEqual(result.physical_cost, D("1001.4"))
        self.assertEqual(result.cash_sub_stocks, {B: 100, "M": 0})
        self.assertEqual(result.cash_sub_deposit, D(1100))
        self.assertEqual(result.cash_sub_ratio, D(1000) / D(3000))
        self.assertEqual(result.cash_sub_ref_value, D(1004))
        self.assertEqual(result.fees_and_tax, D("1001.4") * D(".00011"))
        self.assertEqual(result.total_cash_flow, D("3007.4") + result.fees_and_tax)
        self.assertEqual(result.per_etf_unit_value, result.total_cash_flow / 1000)
        capped = v.estimate_basket_execution(replace(pcf, max_cash_ratio=D(".3")), "BUY", 1, FEES)
        self.assertFalse(capped.executable)
        self.assertEqual(capped.reason, "max_cash_ratio_exceeded")
        disabled = v.estimate_basket_execution(pcf, "BUY", 1, FEES, allow_cash_sub=False)
        self.assertEqual(disabled.unfillable_stocks, {B: 100})
        self.assertFalse(disabled.executable)

        sale = v.estimate_basket_execution(pcf, "SELL", 2, FEES)
        self.assertEqual(sale.unfillable_stocks, {A: 100, B: 100})
        self.assertEqual(sale.physical_cost, D(2999))
        self.assertEqual(sale.fees_and_tax, D(2999) * D(".00061"))
        self.assertEqual(sale.total_cash_flow, D(3013) - sale.fees_and_tax)
        self.assertEqual(v.get(A).asks[0][1], 60)

    def test_shortfall_and_cross_market_parity_with_cr(self):
        v = MarketView()
        v.update(quote(qty=50))
        v.update(quote(B, "19.99", "20.01", qty=80))
        result = v.estimate_basket_execution(PCF, "BUY", 1, FEES)
        self.assertFalse(result.executable)
        self.assertEqual(result.unfillable_stocks, {A: 50})
        self.assertEqual(result.cash_sub_stocks, {B: 20})
        self.assertEqual(result.cash_sub_deposit, D(220))
        v.update(quote())
        cross = replace(PCF, components=(STOCK, replace(OPTION, is_cross_market=True)))
        result = v.estimate_basket_execution(cross, "BUY", 1, FEES)
        p = MultiAssetPortfolio(5000)
        p.seed_position(A, 100)
        cr = CreationRedemptionEngine().create(p, cross, 1, v.references(), 1, FEES)
        self.assertEqual((result.cash_sub_deposit, result.cash_sub_ratio),
                         (cr.sub_deposit_frozen, cr.cash_sub_ratio))
        sale = v.estimate_basket_execution(cross, "SELL", 1, FEES)
        self.assertEqual(sale.cash_sub_ref_value, D(1000))
        self.assertEqual(sale.unfillable_stocks, {})
        self.assertEqual(v.estimate_basket_execution(
            cross, "SELL", 1, FEES, cross_market_cash=False
        ).unfillable_stocks, {B: 20})


class TestMatcher(unittest.TestCase):
    def setUp(self):
        self.m = HybridMatcher(ETF)
        self.m.on_market_exchange(event(quote()))

    def test_sweeps_and_snapshot_refresh(self):
        m = self.m
        two = replace(quote(), asks=((D("10.01"), 100), (D("10.02"), 100)))
        m.on_market_exchange(event(two))
        for i, expected in enumerate(("10.01", "10.02")):
            status, fills = m.on_order_arrival(live(i, price="10.02"), 101)
            self.assertEqual((status, fills[0].price, fills[0].liquidity),
                             ("FILLED", D(expected), "TAKER"))
        m.on_market_exchange(event(quote(B)))
        self.assertEqual(m.on_order_arrival(live(3), 102), ("CANCELLED", []))
        m.on_market_exchange(event(two))
        status, fills = m.on_order_arrival(live(4, price="10.02", qty=300), 103)
        self.assertEqual(status, "CANCELLED")
        self.assertEqual([f.qty for f in fills], [100, 100])

    def test_limits_halts_ticks_and_odd_lots(self):
        m = self.m
        up = quote(A, "11", None, limit_up=D(11))
        down = quote(A, None, "9", limit_down=D(9))
        self.assertTrue(down.is_limit_down)
        m.on_market_exchange(event(up))
        self.assertEqual(m.on_order_arrival(live(price="11"), 110), ("CANCELLED", []))
        self.assertEqual(m.validate_order(A, False, "BUY", 12, 100, "IOC", 0), "price_limit")
        m.on_market_exchange(event(down))
        self.assertEqual(m.on_order_arrival(live(side="SELL", price="9"), 111), ("CANCELLED", []))
        m.on_market_exchange(event(quote(A, None, None)))
        self.assertEqual(m.validate_order(A, False, "SELL", 10, 150, "IOC", 150), "suspended")
        self.assertEqual(m.books[A].mark_price, 10)
        m.on_market_exchange(event(quote(qty=150)))
        for side, qty in (("BUY", 150), ("SELL", 50)):
            self.assertEqual(m.validate_order(A, False, side, 10, qty, "IOC", 150), "invalid_lot")
        self.assertIsNone(m.validate_order(A, False, "SELL", 9, 150, "IOC", 150))
        self.assertEqual(m.on_order_arrival(live(side="SELL", price="9", qty=150), 112)[0], "FILLED")
        self.assertEqual(m.validate_order(A, False, "BUY", 9.999, 100, "IOC", 0), "invalid_tick")
        self.assertIsNone(m.validate_order(ETF, True, "BUY", 9.999, 100, "IOC", 0))

    def test_gtx_cancel_passive_priority_and_single_print(self):
        m = self.m
        self.assertEqual(m.on_order_arrival(live(tif="GTX"), 110)[0], "REJECTED")
        m.on_market_exchange(event(quote(acc_volume=10, trade_count=1)))
        orders = [live(i, price="9.99", tif="GTX") for i in range(3)]
        for o in orders:
            self.assertEqual(m.on_order_arrival(o, 100)[0], "ACCEPTED")
        self.assertEqual([o.ahead for o in orders], [100, 200, 300])
        self.assertTrue(m.on_cancel_arrival(1, 112))
        self.assertFalse(m.on_cancel_arrival(1, 113))
        fills = m.on_market_exchange(event(quote(ts=120, acc_volume=260, trade_count=2)))
        self.assertEqual([(f.order_id, f.qty) for f in fills], [(0, 100), (2, 50)])
        self.assertTrue(all(f.liquidity == "MAKER" for f in fills))
        fills = m.on_market_exchange(event(quote(A, "9.97", "9.98", ts=130)))
        self.assertEqual((fills[0].qty, fills[0].price), (50, D("9.99")))
        self.assertFalse(m.working)


class TestSession(unittest.TestCase):
    def test_exchange_local_and_response_clocks(self):
        seen = {}

        class Strategy(BaseArbStrategy):
            def on_timer(self, ctx, ts):
                book = ctx.market.get(A)
                order = ctx.working_orders.get(1)
                seen[ts] = (book.best_ask if book else None,
                            ctx.portfolio.get_bucket(A).total(), order.remaining if order else None)

            def on_market(self, ctx, event):
                if ctx.now == 110:
                    return AssetOrderIntent(A, "BUY", 10.02, 100)

        s = run_day(Strategy(), [quote(), quote(ask="10.02", ts=115)])
        self.assertEqual(seen[100], (None, 0, None))
        self.assertEqual(seen[110], (D("10.01"), 0, 100))
        self.assertEqual(seen[115], (D("10.01"), 0, 100))
        self.assertEqual(seen[120], (D("10.01"), 0, 100))
        self.assertEqual(seen[125], (D("10.02"), 100, None))
        trade, = s.trades_log
        self.assertEqual((trade["exchange_ts"], trade["ts"], trade["price"]), (115, 123, D("10.02")))
        self.assertEqual(s.portfolio.cash_frozen_orders, 0)

    def test_local_validation_cannot_see_future_halt(self):
        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                if ctx.now == 110:
                    return AssetOrderIntent(A, "BUY", 10.01, 100)

        s = run_day(Strategy(), [quote(), quote(ts=105, valid=False)])
        self.assertEqual([r.status for r in s.orders_log], ["PENDING_NEW", "REJECTED"])
        self.assertEqual((s.orders_log[-1].ts, s.orders_log[-1].reason), (123, "suspended"))
        self.assertEqual(s.portfolio.cash_available, D(10000))

    def test_cancel_uses_exchange_balance_during_inflight_partial_fill(self):
        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                if ctx.now == 110:
                    return AssetOrderIntent(A, "BUY", 10.01, 200, "LIMIT")

            def on_timer(self, ctx, ts):
                if ts == 115:
                    return CancelOrder(1)

        s = run_day(Strategy(), [quote(), quote(ts=105)])
        self.assertEqual([(r.ts, r.status, r.qty) for r in s.orders_log[-2:]],
                         [(123, "PARTIAL_FILL", 100), (128, "CANCELLED", 100)])
        self.assertEqual(s.portfolio.get_bucket(A).total(), 100)
        self.assertEqual(s.portfolio.cash_frozen_orders, 0)

    def test_partial_limit_cancel_and_forced_release(self):
        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                return [AssetOrderIntent(A, "BUY", 10.01, 200, "LIMIT"),
                        AssetOrderIntent(A, "BUY", 9.99, 100, "GTX")]

            def on_order_event(self, ctx, event):
                if event["status"] == "PARTIAL_FILL":
                    return CancelOrder(event.order_id)

        risk = ArbRiskGuard(ArbRiskConfig(msg_fee=D(".02")))
        s = run_day(Strategy(), [quote()], risk=risk)
        self.assertEqual([r.order_id for r in s.orders_log if r.status == "CANCELLED"], [1, 2])
        self.assertEqual(s.orders_log[-1].reason, "end_of_day")
        self.assertFalse(s.working_orders)
        self.assertEqual(s.portfolio.cash_frozen_orders, 0)
        self.assertEqual(s.portfolio.cash_available, D(10000) - D(1001) * D("1.00011") - D(".06"))
        self.assertEqual(s.summary_dict()["compliance"]["total_msgs"], 3)
        s.portfolio.check_invariants()

    def test_premium_create_hedge_and_risk_cutoff(self):
        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                if event.symbol == B:
                    return BasketOrderIntent((AssetOrderIntent(A, "BUY", 10.01, 100),
                                              AssetOrderIntent(B, "BUY", 20.01, 100)), "basket")

            def on_order_event(self, ctx, event):
                if event.status == "FILLED" and event.symbol == B:
                    return [AssetOrderIntent(A, "BUY", 10.01, 100), CreateIntent(ETF, 1)]

            def on_cr_event(self, ctx, event):
                if event.status == "ACCEPTED":
                    return AssetOrderIntent(ETF, "SELL", 3.10, 1000)

        risk = ArbRiskGuard(ArbRiskConfig(max_unhedged_notional=D(3500)))
        s = run_day(Strategy(), [quote(ETF, "3.10", "3.11", qty=1000), quote(),
                                 quote(B, "19.99", "20.01")], PCF, risk=risk)
        self.assertEqual([t["symbol"] for t in s.trades_log], [A, B, ETF])
        self.assertEqual([r.reason for r in s.orders_log if r.status == "REJECTED"],
                         ["max_unhedged_notional"])
        self.assertEqual(s.cr_events_log[0].ts, 135)
        self.assertEqual(s.settlements_log, [])
        self.assertEqual(s.portfolio.cash_frozen_component, 2)
        self.assertEqual(s.trades_log[-1]["exchange_ts"], 140)
        expected = D(10000) - D(3002) * D("1.00011") - 2 + D(3100) * D(".99994")
        self.assert_flat(s, expected)

    def test_discount_redeem_and_sell(self):
        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                if event.symbol == B:
                    return AssetOrderIntent(ETF, "BUY", 2.9, 1000)

            def on_order_event(self, ctx, event):
                if event.status == "FILLED" and event.symbol == ETF:
                    return RedeemIntent(ETF, 1)

            def on_cr_event(self, ctx, event):
                return BasketOrderIntent((AssetOrderIntent(A, "SELL", 9.99, 100),
                                          AssetOrderIntent(B, "SELL", 19.99, 100)))

        s = run_day(Strategy(), [quote(ETF, "2.89", "2.90", qty=1000),
                                 quote(), quote(B, "19.99", "20.01")], PCF)
        self.assertEqual(s.cr_events_log[0].physical_deliveries, {A: 100, B: 100})
        self.assertEqual(s.portfolio.fees["stamp_duty"], D("1.499"))
        self.assertEqual(s.settlements_log, [])
        expected = D(10000) - D(2900) * D("1.00006") + 2 + D(2998) * D(".99939")
        self.assert_flat(s, expected, receivable=2)

    def assert_flat(self, session, expected, receivable=0):
        p = session.portfolio
        p.check_invariants()
        self.assertEqual(sum(b.total() for b in p.positions.values()), 0)
        self.assertEqual(p.cash_frozen_orders + p.cash_frozen_sub_deposit, 0)
        self.assertEqual(p.cash_available, expected - receivable)
        self.assertEqual(p.total_equity({}), expected)
        self.assertEqual(session.equity_curve[-1]["equity"], expected)
        self.assertEqual(session.summary_dict()["final_equity"], expected)


class TestRisk(unittest.TestCase):
    def setUp(self):
        self.p = MultiAssetPortfolio(10000)
        self.market = MarketView()
        self.market.update(quote())
        self.market.update(quote(ETF, ".999", "1.001"))
        self.args = (AssetOrderIntent(A, "BUY", 10, 100), self.p, SINGLE, self.market)

    def test_signed_hedge_against_inventory(self):
        guard = ArbRiskGuard(ArbRiskConfig(max_unhedged_notional=D(500)), {ETF: 1000})
        self.p.seed_position(ETF, 1000)
        self.p.apply_fill(A, False, "BUY", 10, 100, FEES)
        self.assertEqual(guard.check_new_order(*self.args, 120, False), "max_unhedged_notional")
        self.assertEqual(guard.check_new_order(*self.args, 120, True), "max_unhedged_notional")
        self.p.apply_fill(ETF, True, "SELL", 1, 1000, FEES)
        self.assertEqual(guard.unhedged_notional(self.p, SINGLE, self.market), 0)
        self.assertEqual(guard.unhedged_notional(self.p, SINGLE, self.market, {}), 1000)

    def test_stale_and_message_windows(self):
        guard = ArbRiskGuard(ArbRiskConfig(stale_ns=20))
        self.assertEqual(guard.check_new_order(*self.args, 130, False), "stale_weight_ratio")
        self.market.update(quote(B, "19.99", "20.01", ts=128))
        self.assertEqual(self.market.stale_weight_ratio(PCF, 130, 20), D(1) / 3)
        guard = ArbRiskGuard(ArbRiskConfig(max_msgs_per_sec=1, max_daily_msgs=2))
        guard.record_message(110)
        self.assertEqual(guard.check_new_order(*self.args, 111, False), "rate_limit_1s")
        self.assertIsNone(guard.check_new_order(*self.args, 1_000_000_110, False))
        guard.record_message(1_000_000_110)
        self.assertEqual(guard.check_new_order(*self.args, 2_000_000_110, False), "rate_limit_daily")
        self.assertEqual(guard.compliance_metrics()["rate_limit_rejects"], 2)
        guard = ArbRiskGuard(ArbRiskConfig(min_orders_for_cancel_ratio=1))
        guard.record_message(110)
        guard.record_message(120, cancel=True)
        self.assertEqual(guard.check_new_order(*self.args, 121, False), "cancel_ratio_limit")


class TestFeedAndFIFO(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.open_ns = int(datetime(2026, 9, 1, 9, 30,
                                    tzinfo=timezone(timedelta(hours=8))).timestamp()) * 10**9

    def write_quotes(self, times):
        rows = [dict(ts=ts, wind_code=A, bid_price_1=99900, bid_volume_1=100,
                     ask_price_1=100100, ask_volume_1=100, pre_close=100000, price=100000)
                for ts in times]
        pq.write_table(pa.Table.from_pylist(rows), self.root / "basket_quotes.parquet")

    def test_timestamp_units_sessions_and_limits(self):
        self.write_quotes([20260901092959999, 20260901093000000, self.open_ns // 10**6 + 1,
                           self.open_ns + 2_000_001, 20260901113000000, 20260901125500000,
                           20260901130000000, 20260901145700000])
        events = load_basket_events(self.root, SINGLE, feed_latency_ns=15, etf_mode="l2_book")
        self.assertEqual([e.exch_ts - self.open_ns for e in events],
                         [0, 10**6, 2_000_001, 12600 * 10**9])
        self.assertTrue(all(e.local_ts == e.exch_ts + 15 for e in events))
        book = events[0].payload
        self.assertEqual((book.limit_down, book.limit_up, book.best_ask), (8, 12, D("10.01")))
        self.assertEqual(len(load_basket_events(self.root, SINGLE, trading_hours_only=False)), 8)

    def test_mixed_fifo_u1_takers_maker_and_auction_seed(self):
        self.write_quotes([self.open_ns])
        orders, trades = [], []

        def order(ms, oid, side, price, kind="0"):
            orders.append(dict(ts=self.open_ns + ms * 10**6, wind_code=ETF,
                               exchange_order_id=oid, order_type=kind, order_code=side,
                               price=price, volume=100))

        def trade(ms, tid, bid, ask, aggressor, price):
            trades.append(dict(ts=self.open_ns + ms * 10**6, wind_code=ETF, trade_id=tid,
                               bid_order_id=bid, ask_order_id=ask, bs_flag=aggressor,
                               trade_code="0", price=price, volume=100))

        order(-1, 1, "B", 10000)
        order(-1, 2, "S", 10010)
        order(0, 3, "S", 0, "U")
        order(1, 4, "B", 0, "1")
        trade(1, 5, 4, 2, "B", 10010)
        order(2, 6, "B", 10000)
        order(2, 7, "S", 10000)
        trade(2, 8, 1, 7, "S", 10000)
        order(3, 9, "S", 10000)
        trade(3, 10, 6, 9, "S", 10000)
        pq.write_table(pa.Table.from_pylist(orders), self.root / "etf_order.parquet")
        pq.write_table(pa.Table.from_pylist(trades), self.root / "etf_trade.parquet")
        events = load_basket_events(self.root, SINGLE, etf_mode="l3_fifo", feed_latency_ns=10)
        self.assertEqual([e.kind for e in events[:3]], ["l3_raw", "l3_book", "quote"])
        self.assertEqual(events[1].payload.asks, ((D("1.001"), 200),))
        self.assertTrue(all(e.exch_ts >= self.open_ns for e in events))

        class Strategy(BaseArbStrategy):
            def on_market(self, ctx, event):
                if event.symbol == A:
                    return [AssetOrderIntent(A, "BUY", 10.01, 100),
                            AssetOrderIntent(ETF, "BUY", 1.001, 200),
                            AssetOrderIntent(ETF, "BUY", 1, 100, "GTX")]
                if ctx.market.get(A) and event.payload.asks:
                    return AssetOrderIntent(ETF, "BUY", 1.001, 100)

        s = ArbSession(events, SINGLE, MultiAssetPortfolio(5000), CreationRedemptionEngine(),
                       Strategy(), FEES, ArbRiskGuard(), "l3_fifo", 5, 8).run()
        self.assertEqual(s.matcher.history.stats["priced_special_orders"], 2)
        self.assertEqual([t["order_id"] for t in s.trades_log], [1, 2, 2, 3])
        maker = s.trades_log[-1]
        self.assertEqual((maker["exchange_ts"], maker["liquidity"]),
                         (self.open_ns + 3_000_000, "MAKER"))
        self.assertEqual(s.portfolio.get_bucket(ETF).total(), 300)
        expected = D(5000) - D(1001) * D("1.00011") - D("300.2") * D("1.00006")
        self.assertEqual(s.portfolio.cash_available, expected)
        s.portfolio.check_invariants()


if __name__ == "__main__":
    unittest.main()
