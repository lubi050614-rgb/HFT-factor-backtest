"""Synthetic FIFO tests for child quantity accounting and decision-time feature isolation."""
import unittest
import numpy as np
import polars as pl
from .split import fe,MS,NS,plan,replay
from .split_flow import features,routing,pick
from .tests import T,tape


def task():
    return pl.DataFrame(dict(decision_ns=[T],task_id=['t'],bid_qty=[300],
                             ask_qty=[100],limit_raw=[9980],ask_raw=[10010]))


def run(day,policy,size=400,p=None):
    return replay(day,task() if p is None else p,policy,size).to_dicts()[0]


class ChildOrders(unittest.TestCase):
    def test_qty_bounds(self):
        qty,post = plan('depth_post',np.array([[13,32],[451270,400],[1100000,3]]))
        np.testing.assert_equal(qty,[250000,451200,1000000])
        np.testing.assert_equal(post,[True,True,False])
        with self.assertRaises(ValueError):
            plan('depth_wait',np.array([[np.nan,10]]))

    def test_no_double_spend(self):
        # At t=2 ms the 300 bid is taken. At +1.006s and +5.902s no replacement has arrived.
        a = run(late_ask(7000,40),'retry')
        self.assertEqual((a['first_qty'],a['mid_qty'],a['last_qty']),(300,0,0))
        self.assertEqual((a['mid_target'],a['last_target']),(100,100))

    def test_wait_after_partial(self):
        a = run(late_ask(7000,40),'half_wait')
        self.assertEqual((a['first_qty'],a['post_qty'],a['mid_qty'],a['last_qty']),(200,0,100,0))
        self.assertEqual(a['value_raw'],3000000)

    def test_cancel_ack_at_exact_boundary(self):
        # A new sell joins after GTX arrival, followed by cancellation of the original queue.
        # The trade at cancellation arrival fills our order first. Residual IOC only after reports.
        day = late_ask(1002,40)
        a = run(day,'half_post')
        self.assertEqual((a['first_qty'],a['post_qty'],a['mid_target']),(200,40,160))
        self.assertEqual((a['cancel_fills'],a['mid_qty'],a['last_target']),(40,100,60))

    def test_cancel_already_effective(self):
        a = run(late_ask(1003,40),'half_post')
        self.assertEqual((a['post_qty'],a['mid_target']),(0,200))

    def test_full_before_cancel(self):
        a = run(late_ask(50,200),'half_post')
        self.assertEqual((a['post_qty'],a['orders'],a['cancel_requested']),(200,2,0))

    def test_no_gtx_on_full_initial(self):
        a = run(late_ask(7000,40),'depth_post',200)
        self.assertEqual((a['first_qty'],a['orders']),(200,1))

    def test_gtx_reject_repair(self):
        a = run(late_ask(7000,40),'half_post',400,task().with_columns(ask_raw=pl.lit(10000)))
        self.assertEqual((a['rejects'],a['mid_target'],a['post_qty']),(1,200,0))

    def test_guard(self):
        with self.assertRaises(ValueError):
            run(tape(),'once',400,pl.concat([task(),task()]))

    def test_no_local_feed_yet(self):
        self.assertEqual(run(tape(7000),'retry')['sent'],0)

    def test_flow_prefix(self):
        p = task().with_columns(decision_ns=pl.lit(T+40*MS))
        self.assertTrue(features(late_ask(65,40),p).equals(features(late_ask(7000,40),p)))
        q = task().with_columns(decision_ns=pl.lit(T+2000*MS))
        self.assertEqual(features(late_ask(1600,40),q)['trade_net_1000ms'][0],.00004)

    def test_stop_when_harmful(self):
        x = pl.DataFrame(dict(imbalance=np.arange(800.),extra=np.ones(800),gain=np.ones(800)))
        _,rule = pick(x)
        self.assertIsNone(rule)
        self.assertFalse(routing(x,rule).any())


def late_ask(when,amount):
    rows = []
    def order(t,i,side,price,q):
        rows.append((T+t*MS,i,'order',dict(exchange_order_id=i,order_code=side,
                    order_type='0',price=price,volume=q)))
    def trade(t,i,b,a,q):
        rows.append((T+t*MS,i,'trade',dict(trade_id=i,bid_order_id=b,ask_order_id=a,
                     trade_code='0' if b else 'C',bs_flag='B',price=10010,volume=q)))
    order(-2000,1,'B',10000,300)
    order(-2000,2,'S',10010,100)
    order(-2000,3,'S',10020,200)
    order(7,4,'S',10010,amount)
    trade(8,5,0,2,100)
    order(when,6,'B',10010,amount)
    trade(when,7,6,4,amount)
    order(8000,8,'B',9990,100)
    return fe.build_fast_day_from_history(rows)


if __name__=='__main__':
    unittest.main(verbosity=2)
