"""Cash components are estimated on T, announced on a later PCF, then paid."""

from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import unittest

from hft_platform.arb import (
    ArbRiskGuard, ArbSession, AssetOrderIntent, BaseArbStrategy, CancelOrder,
    CreateIntent, CreationRedemptionEngine, MultiAssetPortfolio, PCFSnapshot,
    analyze_round_trips,
)
from test_arb_m2 import A, ETF, FEES, SINGLE, event, quote


class TestCashComponent(unittest.TestCase):
    def setUp(self):
        self.p = MultiAssetPortfolio(10000)
        self.cr = CreationRedemptionEngine()
        self.p.seed_position(A, 200)
        self.p.seed_position(ETF, 2000)

    def test_old_actual_equal_and_announcement_missing(self):
        pcf = replace(SINGLE, actual_cash_component=D(2))
        self.cr.create(self.p, pcf, 2, {}, 1, FEES)
        self.assertEqual(len(self.p.pending_settlements), 1)
        item, = self.p.pending_settlements
        self.assertEqual((item.direction, item.baskets, item.status), ("CREATE", 2, "ESTIMATED"))
        self.assertEqual(self.p.cash_available, 9996)
        self.assertEqual(self.p.total_cash(), 10000)
        self.assertEqual(self.p.pending_net_value(), -4)
        self.assertEqual(self.cr.settle_end_of_day(self.p, pcf, {}, "20260908"), [])
        self.assertFalse(item.settled)

    def test_both_directions_negative_actual_and_late_payment(self):
        for action in (self.cr.create, self.cr.redeem):
            action(self.p, SINGLE, 2, {}, 1, FEES)
        self.assertEqual(self.p.cash_available, 9996)
        notice = replace(SINGLE, trade_date="2026-09-02", pre_date=SINGLE.trade_date,
                         actual_cash_component=D(-3))
        self.cr.apply_pcf(self.p, notice)
        self.cr.apply_pcf(self.p, notice)
        self.assertEqual(self.cr.settle_end_of_day(self.p, notice, {}, "20260902"), [])
        self.assertEqual([i.announced_amount for i in self.p.pending_settlements], [6, -6])
        self.assertEqual(self.p.cash_available, 9996)
        paid = self.cr.settle_end_of_day(self.p, notice, {}, "20260904")
        self.assertEqual([(r.cash_delta, r.pnl) for r in paid], [(10, 10), (-6, -10)])
        self.assertEqual(self.p.cash_available, 10000)
        for item in self.p.pending_settlements:
            self.assertEqual((item.visible_date, item.clearing_date, item.settle_date, item.settled_on),
                             ("2026-09-02", "2026-09-02", "2026-09-03", "2026-09-04"))
        self.assertEqual(self.cr.settle_end_of_day(self.p, notice, {}, "20260905"), [])
        self.p.check_invariants()

    def test_null_is_not_zero_and_only_matching_obligations_clear(self):
        self.cr.redeem(self.p, SINGLE, 1, {}, 1, FEES)
        self.assertEqual(self.p.cash_available, 10000)
        self.assertEqual(self.p.pending_net_value(), 2)
        notice = replace(SINGLE, trade_date="2026-09-02", pre_date=SINGLE.trade_date,
                         actual_cash_component=D(0))
        item, = self.p.pending_settlements
        for other in (replace(notice, pre_date=None), replace(notice, pre_date="2026-08-31"),
                      replace(notice, etf_symbol="159919.SZ"), replace(notice, channel="other"),
                      replace(notice, actual_cash_component=None)):
            self.cr.apply_pcf(self.p, PCFSnapshot.from_dict(other.to_dict()))
            self.assertIsNone(item.announced_amount)
        with self.assertRaises(ValueError):
            self.cr.apply_pcf(self.p, replace(notice, unit_shares=900))
        self.cr.apply_pcf(self.p, notice)
        self.assertEqual(self.p.pending_net_value(), 0)
        with self.assertRaises(ValueError):
            self.cr.apply_pcf(self.p, replace(notice, actual_cash_component=D(1)))
        with self.assertRaises(ValueError):
            replace(notice, pre_date=notice.trade_date)
        self.assertEqual(self.cr.settle_end_of_day(self.p, notice, {}, "20260903")[0].pnl, -2)

    def test_future_notice_cannot_change_previous_session(self):
        class Probe(BaseArbStrategy):
            def on_market(self, ctx, e):
                if e.symbol != ETF:
                    return
                self.inputs = (ctx.pcf.to_dict(), ctx.portfolio.cash_available, ctx.market.marks())
                return [AssetOrderIntent(A, "BUY", 9, 100, "LIMIT", "R:BUY"),
                        CreateIntent(ETF, 1, tag="R:CREATE")]

            def on_order_event(self, ctx, order):
                if order.status == "ACCEPTED":
                    return CancelOrder(order.order_id)

        def scenario(actual):
            pcf = replace(SINGLE, trade_date="2026-09-30")
            notice = replace(pcf, trade_date="2026-10-09", pre_date=pcf.trade_date,
                             actual_cash_component=D(actual))
            p = MultiAssetPortfolio(5000)
            p.seed_position(A, 100)
            days = list(map(date.fromisoformat, ("2026-09-30", "2026-10-09", "2026-10-12")))
            cr = CreationRedemptionEngine(settlement_date=lambda d, lag: days[days.index(d)+lag])
            tape = [event(quote()), event(quote(ETF, "1", "1.01", ts=101))]
            s = ArbSession(tape, pcf, p, cr, Probe(), FEES, ArbRiskGuard()).run()
            self.assertIsNone(s.strategy.inputs[0]["actual_cash_component"])
            e, = s.cr_events_log
            self.assertEqual(e.status, "ACCEPTED")
            self.assertIn("PENDING_CANCEL", [o.status for o in s.orders_log])
            before = (s.strategy.inputs, s.orders_log, s.equity_curve, replace(e, cr_id=""),
                      p.cash_available, analyze_round_trips(s))
            self.assertEqual(p.pending_settlements[0].settle_date, "2026-10-12")
            ArbSession(tape, notice, p, cr, BaseArbStrategy(), FEES, ArbRiskGuard()).run()
            self.assertEqual(p.cash_available, 4998)
            self.assertEqual(p.pending_net_value(), -D(actual))
            row, = analyze_round_trips(s)
            self.assertEqual(row["net_pnl"], 5 - D(actual))
            self.assertEqual(row["cash_component_pnl"], 2 - D(actual))
            self.assertEqual(row["theoretical_edge"], -2)
            return before

        self.assertEqual(scenario("2"), scenario("-99999999"))

    def test_announcement_after_due_date_does_not_backdate_payment(self):
        self.cr.create(self.p, SINGLE, 1, {}, 1, FEES)
        self.assertEqual(self.cr.settle_end_of_day(self.p, SINGLE, {}, "20260903"), [])
        notice = replace(SINGLE, trade_date="2026-09-04", pre_date="20260901")
        self.cr.apply_pcf(self.p, notice)
        before = self.p.total_equity({ETF: D(1), A: D(10)})
        self.assertEqual(self.p.cash_available, 9998)
        self.cr.settle_end_of_day(self.p, notice, {}, "20260904")
        self.assertEqual(self.p.cash_available, 9997)
        self.assertEqual(self.p.total_equity({ETF: D(1), A: D(10)}), before)
        item, = self.p.pending_settlements
        self.assertEqual((item.settle_date, item.settled_on), ("2026-09-03", "2026-09-04"))

    def test_zero_estimate_still_requires_announcement(self):
        pcf = replace(SINGLE, est_cash_component=D(0), actual_cash_component=D(0))
        self.cr.redeem(self.p, pcf, 1, {}, 1, FEES)
        item, = self.p.pending_settlements
        self.assertIsNone(item.announced_amount)
        self.cr.apply_pcf(self.p, replace(pcf, trade_date="2026-09-02", pre_date=SINGLE.trade_date,
                                         actual_cash_component=D(-5)))
        self.assertEqual(self.p.pending_net_value(), -5)
        self.assertEqual(self.p.cash_available, 10000)
        self.cr.settle_end_of_day(self.p, pcf, {}, "20260903")
        self.assertEqual(self.p.cash_available, 9995)
