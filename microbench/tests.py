import unittest
from types import SimpleNamespace
import numpy as np
import polars as pl
from hft_autofactor.eval.ic import spearman
from hft_autofactor.explore.screen import non_overlapping_head_edge
from .execution import vwap, probes, markouts, midnight, NS
from .evaluate import ics, matched, net, moments, cuts
from .legacy import head
from .diagnostics import decompose
from .protocol import guard, TRAIN, TEST


class BenchmarkTests(unittest.TestCase):
    def test_decomposition(self):
        df = pl.DataFrame(dict(fill=[.1,.0],fill_control=[.2,.3],maker=[-.2,0.],
            maker_control=[-.6,-.6],unpriced=[0.,0.],n=[100,100]))
        out = decompose(df)
        self.assertAlmostEqual(out['frequency'][0],.3)
        self.assertAlmostEqual(out['quality'][0],.1)
        self.assertIsNone(out['quality'][1])

    def test_prefix_only_legacy(self):
        a = np.arange(20,dtype=float)
        x = np.r_[a,-a-500][:,None]
        y = np.r_[a,np.zeros(20)]
        t = np.arange(40)*16000
        np.testing.assert_allclose(head(x,t,y)[:2],head(x[:20],t[:20],a)[:2])

    def test_guard(self):
        for date in TRAIN+TEST:
            guard(date)
        for date in ('20260908','20260915','20261020','../20260902'):
            with self.assertRaises(ValueError):
                guard(date)

    def test_vwap_and_shortfall(self):
        depth = np.array([[[10000,100],[10010,200]],[[9500,10],[0,0]]])
        px,qty = vwap(depth,np.array([200,20]))
        np.testing.assert_allclose(px,[1.0005,.95])
        np.testing.assert_equal(qty,[200,10])
        self.assertTrue(np.isnan(vwap(depth,0)[0]).all())

    def test_both_leg_fees(self):
        self.assertAlmostEqual(net(10,11,1,1),997.9)
        self.assertAlmostEqual(net(10,9,-1,1),998.1)
        self.assertAlmostEqual(net(1,1,-1,1),-2)

    def test_ic_ties_nulls(self):
        a = np.array([[3,9],[1,9],[3,9],[np.nan,9],[4,9]],float)
        y = np.array([1.,0,2,0,np.nan])
        self.assertAlmostEqual(ics(a,y)[0],spearman(a[:,0],y))
        self.assertTrue(np.isnan(ics(a,y)[1]))

    def test_threshold_no_validation(self):
        fit = SimpleNamespace(date=TRAIN[0],x=np.arange(21)[:,None])
        future = SimpleNamespace(date=TEST[0],x=np.full((200,1),1000))
        np.testing.assert_allclose(cuts([fit,future]),[[1],[19]])

    def test_matched_cells(self):
        np.testing.assert_allclose(matched(np.array([1,3,-1,np.nan]),np.array([1,1,2,2])),[2,2,-1,-1])

    def test_unfilled_zero_not_missing(self):
        values = dict(maker=np.array([2.,0.,np.nan]),conditional=np.array([2.,np.nan,np.nan]))
        m = moments(values,np.ones((3,1),bool))
        self.assertEqual(m['maker'][1][0],2)
        self.assertEqual(m['conditional'][1][0],1)

    def test_markout_partial_fill(self):
        t = midnight(TRAIN[0])+36000*NS
        d = SimpleNamespace(ts=t+np.array([0,1,2,32])*NS,feed_flags=np.array([1,2,3,4]),
            feed_fields=np.array([[9990,10010],[10000,10020],[10010,10030],[10020,10040]]))
        m = markouts(d,[(0,0,t,100),(0,0,t+NS,300)],np.array([[10000,10010]]),np.array([[400,0]]))
        self.assertAlmostEqual(m['mark1'][0,0],17.5)
        self.assertTrue(np.isnan(m['move5'][0,1]))

    def test_invalid_quote_and_lunch(self):
        df = pl.DataFrame(dict(ts_ms=[34200000,34203000,34215000,34218000,41399000,46800000],
            flags=[8,0,0,0,0,0],bid1_px=[1.]*6,ask1_px=[1.01]*6))
        np.testing.assert_equal(probes(df),[1,3,5])

    def test_legacy_vs_project(self):
        rng = np.random.default_rng(18)
        x = rng.integers(-3,5,1000).astype(float)
        x[9::13] = np.nan
        t = np.arange(len(x))*3000+34200000
        y = rng.normal(size=len(t))*.001
        y[-9:] = np.nan
        frame = pl.DataFrame(dict(ts_ms=t,x=x,fwd_mid_ret_60s=y)).with_columns(
            date=pl.lit('sample'),instrument=pl.lit('x'))
        a,b,n,m = head(x[:,None],t,y)[:,0]
        for direction in [1,-1]:
            r = non_overlapping_head_edge(frame,'x',60,direction=direction)
            self.assertEqual(r['n_trades'],n+m)
            self.assertAlmostEqual(r['gross_bps'],direction*(a+b)/(n+m))
            self.assertAlmostEqual(r['best_net_bps'],max(a/n,b/m)-6 if direction>0 else max(-a/n,-b/m)-6)


if __name__=='__main__':
    unittest.main(verbosity=2)
