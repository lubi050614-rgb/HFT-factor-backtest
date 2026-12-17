"""A shadow retry cannot spend the same historical order twice or leak into a later parent."""
from decimal import Decimal as D
from types import SimpleNamespace as NS
from unittest import TestCase

from backtest_review import discount_probe as probe
from hft_platform.arb.feed import _l3_events

MS = probe.MS
START = 5580*10**9


def book(extra=100, price=10010):
    def add(i,side,p,q,ts):
        return (ts,i,"order",dict(order_code=side,order_type="0",exchange_order_id=i,price=p,volume=q))
    hist = [add(1,"B",10000,1000,START),add(2,"S",10010,900,START)]
    if extra:
        hist.append(add(3,"S",price,extra,START+500*MS))
    return list(_l3_events(hist,probe.ETF,lambda *_:MS,True,True,[],None))


def trade():
    return dict(arb_id="ARB-1",direction="DISCOUNT",start_ts=START+10*MS,etf_shares=1000,
                stock_cash_flow="0",cr_cash_flow="0",pending_value="0",
                residual_mark_value="900",etf_cash_flow="-900.9")


class DiscountProbeTests(TestCase):
    def test_only_visible_prices_can_clear_debit(self):
        memory = probe.AskDebit()
        memory.reported([NS(price=11,qty=90)])
        top = NS(valid=True,asks=[(i,100) for i in range(1,11)])
        memory.observe(top)
        self.assertEqual(memory.used[11],90)
        memory.observe(NS(valid=False,asks=[]))
        self.assertEqual(memory.used[11],90)
        memory.observe(NS(valid=True,asks=[(11,30)]))
        self.assertEqual(memory.remaining(NS(asks=[(11,100)]),11),70)
        memory.observe(NS(valid=True,asks=[(12,50)]))
        self.assertFalse(memory.used)

    def test_forecast_precedes_arrival_and_uses_only_reported_fills(self):
        cases = [probe.simulate(book(extra=q),[trade()],D(1))[0] for q in (0,100)]
        self.assertEqual([t["first_forecast"] for t in cases],[900,900])
        self.assertEqual([t["retry_forecast"] for t in cases],[0,100])

    def test_partial_retry_original_limit(self):
        first, = probe.simulate(book(),[trade()],D(1))
        self.assertEqual(first["retry_send"],START+1014*MS)
        self.assertEqual(first["retry_qty"],100)
        self.assertTrue(first["completed"])
        self.assertEqual(first["retry_cost"],D("100.1"))
        self.assertEqual(first["first_arrival"],dict(shown=900,available=900,consumed=0))
        self.assertEqual(first["retry_local"],1000)
        self.assertEqual(first["retry_arrival"],dict(shown=1000,available=100,consumed=900))

    def test_partial_and_consumed_asks(self):
        partial, = probe.simulate(book(extra=50),[trade()],D(1))
        self.assertFalse(partial["completed"])
        self.assertEqual(partial["retry_qty"],50)
        missed, = probe.simulate(book(price=10040),[trade()],D(1))
        self.assertEqual(missed["retry_qty"],0)
        self.assertEqual(missed["retry_arrival"],dict(shown=900,available=0,consumed=900))

    def test_counterfactual_does_not_consume_following_parent(self):
        next_trade = dict(trade(),arb_id="ARB-2",start_ts=START+6000*MS,etf_shares=100,
                          etf_cash_flow="-100.1",residual_mark_value="0")
        first, = probe.simulate(book(),[trade(),next_trade],D(1))
        self.assertTrue(first["completed"])

    def test_mismatched_ledger_is_blocked(self):
        with self.assertRaisesRegex(ArithmeticError,"Opening cash drift"):
            probe.simulate(book(),[dict(trade(),etf_cash_flow="-900")],D(1))
        with self.assertRaisesRegex(ArithmeticError,"Inventory drift"):
            probe.simulate(book(),[trade()],D("1.01"))
