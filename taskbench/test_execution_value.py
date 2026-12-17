"""Synthetic tests for decision visibility, nested comparisons and remaining-quantity costs."""
from types import SimpleNamespace
import numpy as np
import polars as pl
import pytest

from . import execution_value as ev


def example(n=240):
    rng=np.random.default_rng(327)
    key=dict(date=["20260716"]*n, task_id=list(map(str,range(n))), ts_ms=34200000+np.arange(n)*15000)
    x=pl.DataFrame(dict(**key,**{k:np.ones(n) for k in ev.BASE},
                        book_event_intensity_60s=rng.uniform(0,10,n)))
    hit=x[ev.ACTIVITY].to_numpy()>6
    y=pl.DataFrame(dict(**key, maker_qty=hit.astype(int)*5000,policy_left=0,base_left=0,target_qty=10000,
                         move5=np.where(hit,-.1,np.nan),delta_bp=np.where(hit,3.,-1.),
                         wait_delta_bp=-1.,passive_vs_wait_bp=np.where(hit,4.,0.)))
    return x,y


def test_signal_has_incremental_information():
    x,y=example()
    model=ev.fit(x,y)
    report=ev.metrics(model,x,y)
    p=report["prediction"]
    assert p["activity"]["auc"]>.99
    assert p["activity"]["brier"] < p["control"]["brier"]
    assert report["matched"]["queue_cancel_vol"]["auc"]==pytest.approx(1.)
    assert report["policy"]["activity"]["adjusted_bp"]>report["policy"]["always"]["adjusted_bp"]


def test_future_and_labels_cannot_change_decisions():
    x,y=example()
    model=ev.fit(x,y)
    a=ev.decide(model,x)
    assert a.head(90).equals(ev.decide(model,x.head(90)))
    changed=y.with_columns(delta_bp=-pl.col("delta_bp"),wait_delta_bp=pl.lit(1.),
                           passive_vs_wait_bp=-pl.col("passive_vs_wait_bp"),
                           maker_qty=5000-pl.col("maker_qty"),policy_left=pl.lit(2500))
    r1=ev.metrics(model,x,y)
    r2=ev.metrics(model,x,changed)
    assert r1["decision_hash"]==r2["decision_hash"]
    assert r1["prediction"]["activity"]["auc"]>r2["prediction"]["activity"]["auc"]
    for outcome in ("ahead_qty","maker_qty","terminal_report_ns","delta_bp"):
        with pytest.raises(ValueError,match="only decision features"):
            ev.decide(model,x.with_columns(pl.lit(1).alias(outcome)))


def test_penalty_is_only_incremental_and_does_not_double_count_markout():
    x,y=example()
    model=ev.fit(x,y)
    y=y.with_columns(policy_left=pl.lit(3000),base_left=pl.lit(2000),move5=pl.lit(-50.))
    policies=ev.metrics(model,x,y)["policy"]
    assert policies["ioc"]["adjusted_bp"]==0
    assert policies["ioc"]["remaining"]==2000*x.height
    for policy in policies.values():
        assert policy["delta_bp"]==pytest.approx(policy["wait_bp"]+policy["passive_bp"])
        assert policy["adjusted_bp"]==pytest.approx(policy["delta_bp"]-policy["posted"]/x.height)
        assert policy["unfinished"]==x.height
    assert policies["always"]["move5_bp"]==-50


def test_bad_grid_and_unpriced_fail_closed():
    x,y=example()
    with pytest.raises(ValueError,match="misaligned"):
        ev.fit(x,y.reverse())
    with pytest.raises(ValueError,match="unpriced"):
        ev.fit(x,y.with_columns(delta_bp=pl.lit(float("nan"))))
    with pytest.raises(ValueError,match="attribution"):
        ev.fit(x,y.with_columns(delta_bp=pl.lit(1.)))
    with pytest.raises(ValueError,match="size changed"):
        ev.metrics(ev.fit(x,y),x,y.with_columns(target_qty=pl.lit(1000000)))


def test_imbalance_comparison_cannot_use_between_day_pairs():
    x,y=example()
    model=ev.fit(x,y)
    both=pl.concat([x,x.with_columns(date=pl.lit("20260717"))])
    hit=np.repeat([False,True],x.height)
    for group in ev.stratified(both,hit,model).values():
        assert group["pairs"]==group["covered"]==0 and group["auc"] is None


def test_cancel_clock_boundary_and_same_price_depth():
    t=(10*3600-8*3600)*ev.NS
    # Cancellation exactly at t is visible. At t+1ns it must not affect this row.
    tape=SimpleNamespace(ts=np.array([t-60*ev.NS,t-ev.NS,t,t+1]),kind=np.ones(4),
        feed_flags=np.array([0,1,0,2]),feed_fields=np.array([[110,120,100,90],[90,100,200,80]]),
        ask_slot=np.zeros(4),bid_slot=np.full(4,-1),trade_code=np.array([1,0,1,1]))
    fields=ev.recent(tape,np.array([t]),np.array([[110,130,140,500]]))
    assert fields["ask_cancel"][0]==pytest.approx(np.log(2))
    assert fields["bid_cancel"][0]==0
    assert fields["ask_change"][0]==0
    assert fields["bid_change"][0]==pytest.approx(np.log(141/101))
    assert fields["mid_move"][0]==.5


def test_wait_attribution_counts_rejections_and_risk_separately():
    from backtest_review.execution_attribution import attribution, CUTS
    f=pl.DataFrame(dict(wait_left=[0,0,20,0],base_left=[20,0,0,0],policy_left=[0,60,20,0],
        maker_qty=[10,0,0,0],move5=[-.4,None,None,None],reject=[False,True,False,False],
        delta_bp=[3.,1.,2.,0.],wait_delta_bp=[1.,2.,2.,0.],control_post=[True,True,False,False],
        activity_post=[True,False,True,False],book_event_intensity_60s=[*CUTS,80.,90.]))
    result=attribution(f,100)
    policy=result["actions"]["control"]
    assert policy["post"]["rescued"]==policy["post"]["new_misses"]==1
    assert policy["post"]["remaining"]==60 and policy["wait"]["remaining"]==0
    assert policy["post_adjusted_bp"]==pytest.approx(0)
    assert policy["wait_adjusted_bp"]==pytest.approx(1.25)
    assert policy["fill_bp"]==pytest.approx(.5)
    assert policy["reject_bp"]==pytest.approx(-1.75)
    assert policy["extra_bp"]==pytest.approx(-1.25)
    assert result["bands"]["low"]["move5_bp"]==-.4
    assert result["bands"]["high"]["move5_bp"] is None
    assert result["switches"]["removed"]["adjusted_bp"]==-5
    with pytest.raises(ValueError,match="rejected"):
        attribution(f.with_columns(reject=pl.lit(True)),100)
