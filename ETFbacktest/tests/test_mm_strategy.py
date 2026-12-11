import unittest
from decimal import Decimal

from hft_platform.arr_mc import NS
from hft_platform.data import Market
from hft_platform.engine import Session
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.strategy import Cancel, Context

START = (9*3600+33*60-8*3600)*NS
MS = 1_000_000


def book(b=1., a=1.001, qb=100, qa=100):
    return (((b, qb),), ((a, qa),))


def ctx(ms=0, position=500):
    return Context(START+ms*MS, 50000., position, (), 50000.)


class InventoryAndGuard(unittest.TestCase):
    def test_offsets_and_caps(self):
        for net, expected in ((300, {"BUY": .999, "SELL": 1.001}),
                              (-300, {"BUY": 1., "SELL": 1.002}),
                              (500, {"SELL": 1.001}), (-500, {"BUY": 1.})):
            with self.subTest(net=net):
                s = ASOFIMM(100, 500, 500, ofi_enabled=False)
                quotes = s.on_market(ctx(position=500+net), book(), ())
                self.assertEqual({i.side: i.price for i in quotes}, expected)

    def test_pending_accept_adverse_cancel_and_cooldown(self):
        for side, adverse in (("BUY", book(qb=10)), ("SELL", book(qa=10))):
            with self.subTest(side=side):
                s = ASOFIMM(100, 500, 500)
                self.assertEqual(len(s.on_market(ctx(), book(), ())), 2)
                self.assertFalse(s.on_market(ctx(1), adverse, ()))
                event = dict(side=side, order_id=73, price=1. if side=="BUY" else 1.001)
                self.assertEqual(s.on_order_event(ctx(4), dict(event, status="ACCEPTED")), [Cancel(73)])
                self.assertFalse(s.on_timer(ctx(5), ctx(5).now))
                s.on_order_event(ctx(8), dict(event, status="CANCELLED"))
                self.assertFalse(s.on_market(ctx(2000), adverse, ()))
                self.assertEqual([i.side for i in s.on_market(ctx(2001), book(), ())], [side])
                self.assertEqual(s.ofi_cancels, 1)

    def test_cks_price_move_with_balanced_queues(self):
        for sign, side in ((1, "SELL"), (-1, "BUY")):
            s = ASOFIMM(100, 500, 500, ofi_alpha=.5)
            quotes = s.on_market(ctx(), book(), ())
            for oid, q in enumerate(quotes, 10):
                s.on_order_event(ctx(4), dict(side=q.side, price=q.price, order_id=oid, status="ACCEPTED"))
            moved = book(b=1.+sign*.001, a=1.001+sign*.001)
            actions = s.on_market(ctx(10), moved, ())
            oid = s.ask_oid if side == "SELL" else s.bid_oid
            self.assertEqual(actions, [Cancel(oid)])
            self.assertEqual((s.ofi, s.imb), (sign*.5, 0))
            s.on_order_event(ctx(14), dict(side=side, order_id=oid, status="CANCELLED"))
            self.assertFalse(s.on_market(ctx(1014), moved, (("B", 1., 20),)))
            self.assertEqual(s.ofi, sign*.5)
            self.assertEqual([i.side for i in s.on_market(ctx(1015), moved, ())], [side])

    def test_reject_repost_and_drift_only_age_refresh(self):
        s = ASOFIMM(100, 500, 500, ofi_enabled=False)
        s.on_market(ctx(), book(), ())
        s.on_order_event(ctx(4), dict(side="BUY", order_id=51, status="REJECTED"))
        s.on_order_event(ctx(4), dict(side="SELL", order_id=52, price=1.001, status="ACCEPTED"))
        self.assertFalse(s.on_market(ctx(1003), book(), ()))
        self.assertEqual([i.side for i in s.on_market(ctx(1004), book(), ())], ["BUY"])
        self.assertFalse(s.on_timer(ctx(15000), ctx(15000).now))
        self.assertEqual(s.on_market(ctx(15001), book(a=1.002), ()), [Cancel(52)])
        self.assertEqual(s.age_cancels, 1)

    def test_first_visible_depth_after_market_callback_gap(self):
        s = ASOFIMM(100, 500, 500, ofi_alpha=1.)
        quotes = s.on_market(ctx(), book(), ())
        for i, q in enumerate(quotes, 7):
            s.on_order_event(ctx(4), dict(side=q.side, order_id=i, price=q.price, status="ACCEPTED"))
        # A risk halt can suppress the quote callback. A later print may
        # therefore be the first callback delivering the changed local depth.
        actions = s.on_market(ctx(2000), book(b=.999, a=1.), (("S", 1., 100),))
        self.assertEqual(actions, [Cancel(7)])
        self.assertEqual(s.ofi, -1.)

    def test_skew_refresh_partial_and_terminal_repost(self):
        s = ASOFIMM(100, 500, 500, skew_ticks=3, ofi_enabled=False)
        for oid, q in enumerate(s.on_market(ctx(position=580), book(), ()), 31):
            s.on_order_event(ctx(4, 580), dict(side=q.side, price=q.price, order_id=oid, status="ACCEPTED"))
        event = dict(side="BUY", order_id=31)
        self.assertEqual(s.on_order_event(ctx(10, 610), dict(event, status="PARTIAL_FILL")), [Cancel(31)])
        self.assertEqual(s.skew_cancels, 1)
        s.on_order_event(ctx(14, 680), dict(event, status="FILLED"))
        self.assertFalse(s.on_timer(ctx(1013, 680), ctx(1013).now))
        self.assertEqual(s.on_timer(ctx(1014, 680), ctx(1014).now)[0].price, .999)


def fifo_session(base, final_depth):
    p = Portfolio(50000)
    p.inventory["BUY", "YD"] = base
    s = ASOFIMM(100, base, 500)
    events = [Market(START, START+MS, "quote", book()),
              Market(START+8*MS, START+20*MS, "quote", final_depth)]
    order = dict(exchange_order_id=100, order_code="B", order_type="0", price=10000, volume=100)
    sell = dict(order, exchange_order_id=101, order_code="S")
    trade = dict(trade_id=102, bid_order_id=100, ask_order_id=101, trade_code="0",
                 bs_flag="S", price=10000, volume=100)
    history = [(START+t*MS, i, k, r) for t, i, k, r in
               ((6, 100, "order", order), (7, 101, "order", sell), (9, 102, "trade", trade))]
    return Session(events, p, s, dict(type="etf", tick=.001, lot=100, t_plus=0,
                   commission=.00006, minimum=0, multiplier=1),
                   dict(model="historical_fifo", entry_latency_ns=2*MS, resp_latency_ns=2*MS,
                        equity_grid_ns=MS),
                   dict(stale_ns=10*NS, max_position=5000, spread_burst_ticks=8,
                        spread_warn_ticks=3, depth_crit_ratio=.01, cooldown_ns=0),
                   history=history).run()


class LocalFIFO(unittest.TestCase):
    def test_determinism_and_delayed_market_prefix(self):
        adverse = book(b=1.002, a=1.003, qa=10)
        first = fifo_session(500, adverse)
        again = fifo_session(500, adverse)
        self.assertEqual(first.history, again.history)
        self.assertEqual(first.trades, again.trades)
        self.assertEqual([t["qty"] for t in first.trades], [100])
        changed = fifo_session(500, book())
        def prefix(session):
            return [h for h in session.history if h["ts"] < START+20*MS]
        self.assertEqual(prefix(first), prefix(changed))
        self.assertEqual([h["ts"] for h in first.history if h["status"]=="PENDING_CANCEL"],
                         [START+20*MS])
        self.assertFalse(first.strategy.live or first.strategy.pending_new or first.strategy.pending_cancel)

    def test_exact_incremental_pnl_through_base_inventory_drift(self):
        for base in (500, 1500):
            session = fifo_session(base, book(b=1.002, a=1.003))
            mark = Decimal(str(session.mark))
            pnl = session.p.equity(session.mark, session.rule)-50000-base*mark
            self.assertEqual(pnl, Decimal(".244"))
            self.assertNotEqual(mark, Decimal("1.0005"))

