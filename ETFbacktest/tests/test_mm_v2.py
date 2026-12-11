import unittest
from decimal import Decimal
from functools import partial
from unittest.mock import patch

from hft_platform.mm_strategy import ASOFIMM
from hft_platform.strategy import Cancel
from test_mm_strategy import book, ctx, fifo_session


def replay(**flags):
    with patch("test_mm_strategy.ASOFIMM", partial(ASOFIMM, **flags)):
        session = fifo_session(500, book(b=1.002, a=1.003))
    pnl = session.p.equity(session.mark, session.rule) - 50000 - 500 * Decimal(str(session.mark))
    strategy = session.strategy
    return (session.trades, session.history, pnl, strategy.quotes_sent, strategy.ofi_cancels,
            strategy.skew_cancels, strategy.age_cancels, strategy.tfi_cancels, strategy.l5_cancels)


def resting(**kwargs):
    strategy = ASOFIMM(500, 500, 2500, **kwargs)
    for oid, order in enumerate(strategy.on_market(ctx(), book(), ()), 1):
        strategy.on_order_event(ctx(4), dict(status="ACCEPTED", order_id=oid, side=order.side,
                                             price=order.price))
    return strategy


class ASOFIMMV2(unittest.TestCase):
    def test_v2_disabled_is_bit_exact_with_v1(self):
        default = replay()
        self.assertEqual(default, replay(tfi_enabled=False, l5_enabled=False))
        self.assertEqual([t["qty"] for t in default[0]], [100])
        self.assertEqual(default[2], Decimal(".244"))
        self.assertEqual(default[-2:], (0, 0))

    def test_tfi_cancels_on_heavy_sell_flow_and_ignores_tiny_prints(self):
        for flag, side, oid in (("S", "BUY", 1), ("B", "SELL", 2)):
            with self.subTest(side=side):
                s = resting(tfi_enabled=True)
                self.assertEqual(s.on_market(ctx(10), book(), [(flag, 1., 100)]), [])
                self.assertEqual(s.tfi_cancels, 0)
                self.assertEqual(s.on_market(ctx(10), book(), [(flag, 1., 400)]), [Cancel(oid)])
                self.assertEqual((s.tfi_cancels, s.ofi_cancels), (1, 0))
                s.on_order_event(ctx(14), dict(status="CANCELLED", order_id=oid, side=side))
                actions = s.on_market(ctx(4010), book(), ())
                self.assertEqual(s._buy_flow + s._sell_flow, 125)
                self.assertEqual(s.tfi, 0)
                self.assertEqual([a.side for a in actions], [side])

    def test_l5_imbalance_cancels_when_deeper_levels_thin(self):
        depth = (tuple((1. - i*.001, 100 if i == 0 else 10) for i in range(5)),
                 tuple((1.001 + i*.001, 100 if i == 0 else 1000) for i in range(5)))
        for enabled in (False, True):
            s = resting(l5_enabled=enabled)
            actions = s.on_market(ctx(10), depth, ())
            self.assertEqual((s.imb, s.ofi, s.ofi_cancels), (0., 0., 0))
            self.assertEqual(actions, [Cancel(1)] if enabled else [])
            self.assertEqual(s.l5_cancels, int(enabled))
            if enabled:
                self.assertAlmostEqual(s.l5_imb, (109.375 - 1037.5) / (109.375 + 1037.5))

    def test_enabled_replay_is_deterministic(self):
        self.assertEqual(replay(tfi_enabled=True, l5_enabled=True),
                         replay(tfi_enabled=True, l5_enabled=True))

