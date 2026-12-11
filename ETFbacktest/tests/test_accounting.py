import unittest
from pathlib import Path

from hft_platform.ledger import Portfolio,dec
from hft_platform.runner import read,pick_rule
from hft_platform.strategy import OrderIntent

RULES = read(Path(__file__).resolve().parents[1]/"configs/rules/instruments.yaml")


class Accounting(unittest.TestCase):
    def test_futures_round_trip_and_margin(self):
        rule = pick_rule(RULES,dict(exchange="CFFEX",instrument="IF2409"),"2024-07-15")
        p = Portfolio(100000)
        buy = OrderIntent("BUY",3000,1)
        self.assertFalse(p.eligible(buy,rule,[],3000))
        p = Portfolio(500000)
        p.fill(buy,2,3000,rule,0)
        self.assertEqual(p.equity(3000,rule),dec(500000)-dec("41.4"))
        self.assertEqual(p.available(rule,[],3000),dec(500000)-dec("41.4")-270000)
        sell = OrderIntent("SELL",3001,1,offset="CLOSE_TODAY")
        p.fill(sell,1,3001,rule,0)
        p.rollover()
        self.assertFalse(p.eligible(sell,rule,[],3001))
        sell_yd = OrderIntent("SELL",3002,1,offset="CLOSE_YD")
        self.assertTrue(p.eligible(sell_yd,rule,[],3002))
        p.fill(sell_yd,1,3002,rule,0)
        self.assertEqual(p.equity(3002,rule),dec(500900)-sum(p.fees.values()))
        self.assertEqual(p.position,0)

    def test_etf_minimum_freezing_and_sellable_shares(self):
        rule = RULES[0]
        buy = OrderIntent("BUY",2,200)
        sell = OrderIntent("SELL",2,200)
        p = Portfolio(500)
        self.assertFalse(p.eligible(buy,rule,[(buy,200,0)],2))
        value,fee = p.fill(buy,100,2,rule,0)
        self.assertEqual(fee,5)
        self.assertEqual(p.available(rule,[(buy,100,value)],2),95)
        self.assertEqual(p.fill(buy,100,2,rule,value)[1],0)
        self.assertFalse(p.eligible(sell,rule,[],2))
        self.assertTrue(p.eligible(sell,dict(rule,t_plus=0),[],2))
        p.rollover()
        self.assertFalse(p.eligible(sell,rule,[(sell,100,0)],2))
        self.assertTrue(p.eligible(sell,rule,[],2))
        p.fill(sell,200,2,rule,0)
        self.assertEqual(p.cash,490)
