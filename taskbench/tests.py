"""No historical inputs."""
import unittest
import numpy as np
from .tasks import labels, fe, NS, MS, local_features, schedule, economics
from .scores import masks,tails,choose,overlay

T = 5580*NS


def tape(when=1002,amount=40,withdraw=True):
    history = []
    def order(t,i,side,px,q):
        history.append((T+t*MS,i,'order',dict(exchange_order_id=i,order_code=side,
            order_type='0',price=px,volume=q)))
    def trade(t,i,b,a,q):
        history.append((T+t*MS,i,'trade',dict(trade_id=i,bid_order_id=b,ask_order_id=a,
            trade_code='0' if b else 'C',bs_flag='B',price=10010,volume=q)))
    order(0,1,'B',10000,300)
    order(0,2,'S',10010,100)
    order(0,3,'S',10020,200)
    order(5,4,'S',10010,amount)
    if withdraw:
        trade(8,5,0,2,100)
    order(when,6,'B',10010,amount)
    trade(when,7,6,4,amount)
    order(8000,8,'B',9990,100)
    return fe.build_fast_day_from_history(history)


def example(day,ask=10010):
    frame,slices = labels(day,np.array([T]),np.array([[10000,ask]]),(2,1,100),['a'])
    return frame.to_dicts()[0],slices


class Tasks(unittest.TestCase):
    def test_cancel_tie_inflight_partial(self):
        a,f = example(tape())
        self.assertEqual((a['maker_qty'],a['cancel_inflight_qty'],a['fallback_qty']),(40,40,60))
        self.assertEqual(a['fallback_arrival_ns'],T+1006*MS)
        self.assertEqual(f['qty'].sum(),40)
        self.assertAlmostEqual(a['delta_cny'],.04*(1-.00006))

    def test_late_print(self):
        r,f = example(tape(1003))
        self.assertEqual((len(f),r['maker_qty'],r['fallback_qty']),(0,0,100))

    def test_blocked_by_queue(self):
        r,_ = example(tape(withdraw=False))
        self.assertEqual(r['maker_qty'],0)
        self.assertEqual(r['ahead_qty'],100)

    def test_fill_before_cancel(self):
        r,_ = example(tape(50,100))
        self.assertEqual((r['maker_qty'],r['fallback_qty'],r['cancel_request_ns']),(100,0,0))

    def test_gtx_reject(self):
        r,_ = example(tape(),10000)
        self.assertTrue(r['gtx_cross'])
        self.assertEqual(r['fallback_arrival_ns'],T+6*MS)

    def test_mark_and_fee(self):
        rem,fee,net = economics(np.array([50,100]),np.array([500000,1000000]),100,
                                  np.array([.9,np.nan]),np.ones(2))
        np.testing.assert_allclose(net,[-5.003,-.006])
        np.testing.assert_equal(rem,[50,0])

    def test_prefix(self):
        at = np.array([T+10*MS])
        a,x = local_features(tape(),at)
        b,y = local_features(tape(500,100),at)
        # Compare before the extra order as well as the late print.
        np.testing.assert_equal(local_features(tape(),np.array([T]))[0],
                                local_features(tape(500,100),np.array([T]))[0])
        np.testing.assert_equal(a[:,:2],b[:,:2])
        for k in x:
            np.testing.assert_equal(x[k],local_features(tape(500),at)[1][k])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            schedule(np.array([T,T+NS]),2*MS,NS)

    def test_no_validation_selection(self):
        x = np.arange(1000.)[:,None]
        train = (x[:,0]<800)
        lo,hi = tails(x,train)
        self.assertLess(hi[0],800)
        acts = masks(x,lo,hi)
        delta = np.where(x[:,0]<20,1.,-1.)
        c,base = choose(acts,delta,train)
        delta[~train] = 1e8
        np.testing.assert_equal(choose(acts,delta,train)[0],c)
        extra = overlay(acts,base[:,0],delta,train,~train)
        self.assertEqual(extra['overlay'][0],'none')


if __name__=='__main__':
    unittest.main(verbosity=2)
