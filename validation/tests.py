import unittest
import numpy as np
import polars as pl
from .build import check,NEW,AUX,SZ,EXCLUDE,NAMES,PRIMARY,ROOT,RESULT,CONC
from .freeze import act,transform,similarities,baskets
from .evaluate import cooldown,measure
from .stats import holm,trials,contrast,aggregate

class TestValidation(unittest.TestCase):
    def test_dates(self):
        for bad in ['20260915','20261020','20260902','20261131','20261309']:
            with self.assertRaises(ValueError): check(bad,True)
        with self.assertRaises(ValueError): check('20261021')
        self.assertFalse(set(NEW)&EXCLUDE)
        self.assertFalse(set(AUX)&set(SZ))
        self.assertEqual(len(set(NAMES)),167)

    def test_ties(self):
        a=np.array([[-2.],[0.],[0.],[0.],[2.],[np.nan]])
        np.testing.assert_equal(act(a,np.zeros((2,1))).ravel(),[-1,0,0,0,1,0])
        z=transform(a,a,np.ones(1))
        np.testing.assert_allclose(z.ravel(),[-.8,0,0,0,.8,np.nan])
        np.testing.assert_equal(transform(a[:2],a,np.ones(1)),z[:2])

    def test_opposite(self):
        a=np.arange(200,dtype=float)
        b=-a
        b[10:20]=np.nan
        r,o,n,t=similarities(np.column_stack([a,b]),np.ones(2))
        self.assertGreater(abs(r[0,1]),.99)
        self.assertLess(o[0,1],-.9)
        self.assertEqual(n[0,1],190)

    def test_ablation(self):
        v=np.ones((2,167))
        keep=np.ones(167,dtype=bool)
        keep[1]=False
        names,z=baskets(v,keep,True,True)
        self.assertEqual(z[0,names.index('extended')],166)
        self.assertEqual(z[0,names.index('variant/'+NAMES[0])],165)
        self.assertEqual(z[0,names.index('variant/'+NAMES[1])],167)

    def test_shared_cooldown(self):
        np.testing.assert_equal(cooldown(np.array([0,60000,61000,62000]),np.array([[1.],[-1.],[-1.],[1.]]),60).ravel(),[1,0,-1,0])

    def test_economics(self):
        g=dict(filled=np.array([500,0]),mk_exit60=np.array([1.,np.nan]),limit_px=np.ones(2),
               entry_px=np.ones(2),tk_exit60=np.ones(2),entry_qty=np.full(2,1000),
               queue=np.array([1,-1]),move5=np.array([-1.,np.nan]))
        s=measure(np.arange(2),np.ones(2)*.001,g,60,1,1000)
        np.testing.assert_allclose(s['ev'],[-.9,0])
        np.testing.assert_allclose(s['reference'],[-.45,-.45])
        np.testing.assert_equal(s['reject'],[0,1])

    def test_paired(self):
        b=np.ones((8,3,6))
        a=b.copy()
        a[:,:,0]+=1
        d=contrast(a,b,*trials(8))
        self.assertEqual((d['delta'],d['lo'],d['hi'],d['p_daily']),(1.,1.,1.,1/256))
        np.testing.assert_allclose(holm([.5,.01,.02]),[.5,.03,.04])

def run():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestValidation))
    if not result.wasSuccessful(): raise SystemExit(1)

if __name__=='__main__': run()
