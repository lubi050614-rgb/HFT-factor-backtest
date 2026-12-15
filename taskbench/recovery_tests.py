"""Synthetic execution boundaries. No market files required."""
from types import SimpleNamespace as Obj
import unittest
import numpy as np
import polars as pl
from arbbench.sell import Pulse,Routed
from arbbench.tests import PCF,ETF,quote
from .tests import T
from .recovery import MS,SIZE,TARGETS,fe,trace,initial_gap,fit,predict,gate


def path(added):
    orders = [(-200,'B',10000,300),(-200,'S',10010,1000),
              (added,'B',10000,100),(2000,'B',10000,100)]
    day = fe.build_fast_day_from_history([
        (T+t*MS,i,'order',dict(exchange_order_id=i,order_code=s,
          order_type='0',price=p,volume=q)) for i,(t,s,p,q) in enumerate(orders,1)])
    return trace(day,np.array([T]),np.array([9980]),400)[0]


class Recovery(unittest.TestCase):
    def test_arrival_priority_and_new_volume(self):
        r = path(502)
        np.testing.assert_array_equal(r[2:5,2:4],[[100,0],[200,100],[200,100]])
        np.testing.assert_array_equal(r[[1,4,5],4],[200,200,0])
        np.testing.assert_array_equal(path(1007)[[1,4,5],4],[200,100,100])

    def test_filled_below_bid(self):
        np.testing.assert_array_equal(initial_gap(400,200,np.array([100,300,500])),[200,100,0])

    def test_fixed_preprocessing(self):
        x = pl.DataFrame(dict(x=np.arange(20.)))
        y = pl.DataFrame({k:np.arange(20)>=10 for k in TARGETS})
        m = fit(x,y,['x'])
        z = pl.DataFrame(dict(x=[1.,float('nan'),1e8]))
        got = predict(z,m)['cover_1s']
        self.assertAlmostEqual(got[0],predict(x,m)['cover_1s'][1])
        self.assertAlmostEqual(got[1],.5)
        self.assertLess(got[0],got[2])

    def test_deadline_veto(self):
        p = {k:np.full(4,.2) for k in TARGETS}
        p['miss_6s'][1] = .201
        p['cover_1s'][2] = .1
        p['miss_1s'][3] = .3
        np.testing.assert_array_equal(gate(p,dict(cover_1s=.2,miss_1s=.2)),[True,False,False,False])


class ReportClock(unittest.TestCase):
    def setUp(self):
        self.ctx = Obj(now=T,pcf=PCF,market={ETF:quote(ETF,'3.45','3.451',t=T,n=800000).payload},
                       working_orders={})
        self.s = Routed('half_post')
        self.s.on_init(self.ctx)
        self.key = 'ARB-0001'
        self.s.state,self.s.arb_id = 'CREATING',self.key
        self.first = self.s.on_cr_event(self.ctx,Obj(direction='CREATE',status='ACCEPTED',
                    tag=self.key+':CREATE',etf_shares=SIZE))

    def pulse(self,ms):
        self.ctx.now = T+MS*ms
        return self.s.wake(self.ctx,Pulse(self.key,ms))

    def report(self,order,status,qty=0):
        return self.s.on_order_event(self.ctx,Obj(tag=order.tag,symbol=ETF,side='SELL',
                                                qty=qty,status=status))

    def test_cancel_race(self):
        self.assertEqual(self.first.qty,SIZE//2)
        self.assertIsNone(self.pulse(4))
        post = self.report(self.first,'FILLED',SIZE//2)
        self.ctx.working_orders = {5:Obj(tag=post.tag)}
        self.assertIsNotNone(self.pulse(1000))
        self.assertIsNone(self.pulse(1004))
        self.assertIsNone(self.report(post,'PARTIAL_FILL',10000))
        mid = self.report(post,'CANCELLED')
        self.assertEqual(mid.qty,490000)
        self.assertIsNone(self.pulse(1004))
        self.report(mid,'FILLED',mid.qty)
        self.assertEqual(self.s.state,'IDLE')
        self.assertIsNone(self.pulse(5900))

    def test_failed_retry_keeps_round_open(self):
        self.assertIsNone(self.s.wake(self.ctx,Pulse('other',6000)))
        self.assertIsNone(self.s.active['deadline_left'])
        self.pulse(4)
        post = self.report(self.first,'REJECTED')
        self.assertIsNone(self.report(post,'REJECTED'))
        self.report(self.pulse(1004),'CANCELLED')
        self.report(self.pulse(5900),'CANCELLED')
        self.pulse(6000)
        self.assertEqual(self.s.active['deadline_left'],SIZE)
        self.assertEqual(self.s.state,'SELLING_ETF')


if __name__=='__main__':
    unittest.main(verbosity=2)
