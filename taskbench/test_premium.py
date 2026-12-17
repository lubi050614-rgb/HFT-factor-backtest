"""No market data. Check causal cutoffs, PCF cash substitution and paired evaluation."""
from types import SimpleNamespace as Obj
import numpy as np
import pytest

from . import premium as p


def test_boundaries_no_cross_session():
    times=p.grid(0)//p.SEC
    assert len(times)==448
    assert np.diff(times).min()==30
    for t in times:
        assert any(a<t-60<t+300<b for a,b in p.SESSIONS)


def test_flow_keeps_complete_burst_and_excludes_current_tick():
    t=100*p.SEC
    tape=Obj(ts=t+np.array([-110,-100,-100,-40,-30,-20,-10,0,10])*p.MS,
             kind=np.array([0,0,0,1,1,1,1,0,1]),side=np.array([1,0,1,0,0,0,0,1,1]),
             trade_code=np.array([0,0,0,1,1,0,0,0,0]),ask_slot=np.array([-1,-1,-1,1,-1,1,1,-1,1]),
             bid_slot=np.array([-1,-1,-1,-1,1,1,1,-1,1]),bs_flag=np.array([2,2,2,2,2,0,1,2,1]),
             volume=np.array([20,15,5,90,10,5,15,600,800]))
    f=p.flow(tape,np.array([t]))
    assert f["new_100"][0]==.5 and f["cancel_100"][0]==.8 and f["trade_100"][0]==-.5
    assert f["new_500"][0]==-.25
    assert f["activity_100"][0]==pytest.approx(np.log(7))
    tape.volume[-2:]=10000
    assert all(np.array_equal(x,p.flow(tape,np.array([t]))[k]) for k,x in f.items())


def test_quote_staleness_no_future_and_no_forward_fill_after_bad_book():
    ts=np.array([1,2,4])*p.SEC
    at=np.array([1,2,3,4,5,14,15])*p.SEC
    m,_,one,_=p.asof_stock(ts,np.array([10,20,30]),np.array([12,0,32]),at)
    np.testing.assert_allclose(m,[np.nan,11,20,20,31,31,np.nan])
    assert one[3]
    tape=Obj(ts=ts,feed_flags=np.array([1,-1,2]),feed_fields=np.array([[1]*6,[2]*6]))
    np.testing.assert_allclose(p.book_at(tape,at)[:,0],[np.nan,1,np.nan,np.nan,2,2,np.nan])


def test_mandatory_uses_fixed_cash_only():
    c=[Obj(symbol=str(i),shares=10000,substitute_flag="ALLOW") for i in range(100)]
    c[0]=Obj(symbol="0",shares=0,substitute_flag="MUST",fixed_create_cash=20000)
    pcf=Obj(est_cash_component=10000,components=c,unit_shares=1000000)
    quotes={s.symbol:(np.array([0]),np.array([9000]),np.array([11000])) for s in c}
    quotes["0"]=None
    m,_,_,_=p.basket(quotes,pcf,np.array([1]))
    assert m[0]==pytest.approx(1.02)
    del quotes["1"]
    with pytest.raises(ValueError,match="incomplete"):
        p.basket(quotes,pcf,np.array([1]))


def test_prediction_is_label_free_and_models_nested():
    rng=np.random.default_rng(31)
    x=rng.normal(size=(400,len(p.ALL)))
    y=np.tile(x[:,-1,None],(1,len(p.HORIZONS)))
    model=p.fit([dict(x=x,y=y)])
    pred=p.predict(model,x)
    sample=x[:150].copy()
    sample[:,-1]*=-1
    changed=p.predict(model,sample)
    np.testing.assert_allclose(pred["seconds"][:150],changed["seconds"])
    assert not np.allclose(pred["fast"][:150],changed["fast"])
    with pytest.raises(ValueError):
        p.predict(model,np.column_stack([x,y]))
    y[0,0]=np.nan
    report=p.score(dict(y=y,first=2*x[:,-1],one=np.zeros_like(y,dtype=bool)),pred)
    assert report["30"]["n"]==399 and report["60"]["n"]==400
    assert report["60"]["models"]["fast"]["late_ic"]<-.99
    assert report["60"]["models"]["fast"]["ic"]>.99


def test_future_6s_affects_only_labels_and_same_samples():
    from backtest_review.premium_study import delayed,delayed_scores
    rng=np.random.default_rng(7)
    x=rng.normal(size=(160,len(p.ALL)))
    y=rng.normal(size=(160,len(p.HORIZONS)))
    first=rng.normal(size=160)
    first[:10]=np.nan
    row=dict(x=x,y=y,first=first,one=np.zeros_like(y,dtype=bool))
    late=delayed(row)
    assert late["x"] is x
    np.testing.assert_allclose(late["y"][:,0],y[:,0]-first)
    pred=p.predict(p.fit([late]),x)
    assert delayed_scores(late,pred)["60"]["n"]==p.score(row,pred)["60"]["n"]==150
