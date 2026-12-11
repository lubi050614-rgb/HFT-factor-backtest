import unittest

from hft_platform.data import Market
from hft_platform.engine import Session
from hft_platform.fifo_audit import audit
from hft_platform.ledger import Portfolio
from hft_platform.strategy import BaseStrategy, Cancel, OrderIntent


OPEN = 5400*10**9  # 09:30 in Shanghai

def order(oid,side,qty):
    return dict(exchange_order_id=oid,order_code=side,order_type="0",price=10000,volume=qty)

def execution(tid,bid,ask,qty):
    return dict(trade_id=tid,bid_order_id=bid,ask_order_id=ask,volume=qty,
                trade_code="0" if ask and bid else "C",bs_flag="S",price=10000)


class Pair(BaseStrategy):
    def on_market(self,ctx,depth,trades):
        if ctx.now==OPEN:
            return [OrderIntent("BUY",1.,10,"GTX") for _ in range(2)]
        if ctx.now==OPEN+7:
            return [Cancel(2)]
        return ()


def scenario(latency):
    depth = (((1.,20),),((1.001,20),))
    events = [Market(OPEN+t,OPEN+t,"quote",depth) for t in (0,7,20)]
    session = Session(events,Portfolio(1000),Pair(),
        dict(type="etf",tick=.001,lot=1,t_plus=1,commission=.0001,minimum=0,multiplier=1),
        dict(model="historical_fifo",entry_latency_ns=latency,resp_latency_ns=1,equity_grid_ns=10),
        dict(stale_ns=100,max_position=1000,spread_burst_ticks=10,spread_warn_ticks=4,depth_crit_ratio=.1,cooldown_ns=0))
    history = [(0,"order",order(1,"B",20)),(4,"order",order(2,"B",30)),
               (5,"trade",execution(3,2,0,5)),(6,"trade",execution(4,1,0,20)),
               (8,"order",order(5,"S",18)),(8,"trade",execution(6,2,5,18))]
    for t,kind,row in history:
        session.push(OPEN+t,-1,"history",(kind,row))
    return session.run()


class FifoIntegration(unittest.TestCase):
    def test_cancel_position_latency_shared_print_and_pending_cancel(self):
        early = scenario(2)
        self.assertEqual([(r["order_id"],r["qty"],r["source_trade_id"],r["source_order_id"])
                          for r in early.trades],[(1,10,6,2),(2,8,6,2)])
        self.assertEqual(early.orders[2].reported,0)
        self.assertTrue(any(r["status"]=="CANCELLED" and r["qty"]==2 for r in early.history))
        self.assertFalse(scenario(5).trades)

    def test_confirmation_uses_only_observed_prefix(self):
        src = ([(10000,20)],[])
        history = [(5,1,"order",order(1,"B",20))]
        checks,_,_,stats = audit(history,[(0,src,0,True),(10,src,0,True)])
        self.assertFalse(checks[0]["eligible"])
        self.assertEqual(checks[0]["confirmed_at"],5)
        self.assertTrue(checks[1]["eligible"])
        self.assertEqual(stats["eligible_ns"],5)

    def test_special_order_blocks_confirmation_until_retired(self):
        src = ([(10000,20)],[])
        unknown = dict(order(2,"B",10),order_type="U",price=0)
        history = [(0,1,"order",order(1,"B",20)),(1,2,"order",unknown),
                   (8,3,"trade",execution(3,2,0,10))]
        checks,_,special,_ = audit(history,[(0,src,0,True),(3,src,0,True),(10,src,0,True)])
        self.assertEqual(checks[1]["reason"],"special_order")
        self.assertEqual(checks[1]["confirmed_at"],8)
        self.assertEqual((special[0]["start"],special[0]["end"]),(1,8))

    def test_before_after_boundaries(self):
        history = [(0,1,"order",order(1,"B",20)),(5,2,"trade",execution(2,1,0,10))]
        checks,diffs,_,_ = audit(history,[(5,([(10000,20)],[]),0,True)])
        self.assertTrue(checks[0]["before_depth"])
        self.assertFalse(checks[0]["after_depth"])
        self.assertEqual(checks[0]["reason"],"same_ms_boundary")
        self.assertEqual((diffs[0]["source_qty"],diffs[0]["book_qty"]),(20,10))
