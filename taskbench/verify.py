"""Cross-check costs, fills, splits and score output. Aggregate per task, never as an account."""
import numpy as np
import polars as pl
import json
from .tasks import (RESULT,STORE,WORK,REF,DAYS,TRAIN,TEST,SZ,ROOT,MAIN,PROFILES,CAPACITY,
                    RATE,guard,record,dump,sha)
from arbbench.protocol import BT


def check(ok,why):
    if not ok:
        raise ArithmeticError(why)


def controls(p,actions):
    y = p['delta_bp'].to_numpy()
    w = p['wait_delta_bp'].to_numpy()
    out = []
    for name,post in actions.items():
        a = post.astype(bool)
        gain = np.where(a,y,0.)
        left = np.where(a,p['policy_left'].to_numpy(),p['base_left'].to_numpy())
        exposure = (left-p['base_left'].to_numpy())/p['target_qty'].to_numpy()
        cash = np.where(a,p['delta_cny'].to_numpy(),0.)
        out.append(dict(policy=name,tasks=len(y),posted=int(a.sum()),mean_bp=gain.mean(),
            mean_cny=cash.mean(),wait_only_bp=np.mean(w*a),passive_increment_bp=np.mean((y-w)*a),
            worse=int((gain < -1e-8).sum()),better=int((gain > 1e-8).sum()),
            p01_bp=np.quantile(gain,.01),worst_bp=gain.min(),
            ioc_unfinished=int((p['base_left']>0).sum()),unfinished=int((left>0).sum()),
            remaining_qty=int(left.sum()),marked_pairs=int((a&p['marked'].to_numpy()).sum()),
            penalty_5bp_mean=np.mean(gain-5.*exposure),
            wait_unfinished=int((np.where(a,p['wait_left'].to_numpy(),p['base_left'].to_numpy())>0).sum()),
            maker_filled_qty=int(p['maker_qty'].to_numpy()@a.astype(np.int64))))
    return out


def check_pairs(p,s):
    keys = ['task_id','entry_ms','ttl_s','target_qty']
    check(not p.select(keys).is_duplicated().any(),'duplicate key')
    check(p['delta_bp'].is_finite().all() and not p['delta_bp'].null_count(),'unpriced')
    check(((p['policy_left']>=0)&(p['base_left']>=0)&(p['maker_qty']>=0)&(p['fallback_qty']>=0)
           &(p['policy_left']+p['maker_qty']+p['fallback_qty']==p['target_qty'])
           &(p['base_left']+p['base_qty']==p['target_qty'])).all(),'share mismatch')
    check(((p['policy_value_raw']==p['maker_qty']*p['ask_raw']+p['fallback_value_raw'])
           &(p['fallback_arrival_ns']<p['deadline_ns'])).all(),'cash or clock')
    profit = (p['policy_value_raw']-p['base_value_raw'])*(1-RATE)/10000
    profit += (p['policy_left']-p['base_left'])*p['end_mid']
    np.testing.assert_allclose(profit,p['delta_cny'],rtol=0,atol=1e-7)
    check(not s.join(p,on=keys,how='anti').height,'orphan fill')
    cut = s.group_by(keys).agg(pl.col('qty').sum(),pl.col('fill_ns').min().alias('first'),
                               pl.col('fill_ns').max().alias('last'))
    z = p.join(cut,on=keys,how='left',validate='1:1')
    check(((z['maker_qty']==z['qty'].fill_null(0))&(z['first_fill_ns']==z['first'].fill_null(0))
           &(z['last_fill_ns']==z['last'].fill_null(0))).all(),'slice disagreement')


def run():
    record('sell_verify','legacy',DAYS)
    record('sell_verify','basket',[REF])
    info = json.loads((RESULT/'inputs.json').read_text())
    check(len(info)==len(DAYS)*len(SZ),'coverage')
    frames = []
    for m in info:
        d,c = m['date'],m['code']
        guard('legacy',[d])
        check(c in SZ,'symbol')
        root = STORE/d/c
        for k,v in m['hashes'].items():
            check(sha(root/(k+'.parquet'))==v,'artifact drift')
        p,s,f = (pl.read_parquet(root/(k+'.parquet')) for k in ('pairs','slices','features'))
        check_pairs(p,s)
        frames.append(p.join(f.select('task_id','l3_imb'),on='task_id',validate='m:1').with_columns(
            code=pl.lit(c),date=pl.lit(d),split=pl.lit('train' if d in TRAIN else 'comparison')))
    allp = pl.concat(frames)
    rows = []
    for (split,lat,ttl,size),g in allp.partition_by(['split','entry_ms','ttl_s','target_qty'],as_dict=True).items():
        for scope,sub in [('all',g),('159915',g.filter(pl.col('code')=='159915'))]:
            if size==CAPACITY[-1] and scope=='all':
                continue
            controls0 = controls(sub,dict(always=np.ones(len(sub)),bid_heavy=sub['l3_imb'].to_numpy()>0))
            rows.extend(dict(split=split,scope=scope,entry_ms=lat,ttl_s=ttl,qty=size,**r) for r in controls0)
    pl.DataFrame(rows).write_csv(RESULT/'controls.csv')
    check(allp.height==sum(r['valid']*r['profiles'] for r in info),'missing labels')
    cross = pl.read_csv(RESULT/'parity.csv')
    check(cross.height==10 and not cross['unexplained'].sum(),'parity')
    paths = []
    for profile,filename,n in ((MAIN,'continuous.csv',40),(CAPACITY,'capacity.csv',8)):
        rep = pl.read_csv(RESULT/filename)
        check(rep.height==n and rep['paired'].min()>0,'stateful checks')
        check(rep.select('policy','date','code').n_unique()==n,'duplicate rollup')
        paths.append(rep.with_columns(target_qty=pl.lit(profile[-1])))
    stats = pl.concat(paths).group_by('target_qty','policy').agg(
        pl.col('scheduled','paired','changed','incomplete','ioc_incomplete').sum(),
        *[(pl.col(k)*pl.col('paired')).sum().truediv(pl.col('paired').sum()).alias(k)
          for k in ('predicted_bp','replayed_bp')]).sort('target_qty','policy')
    stats.write_csv(RESULT/'stateful_summary.csv')
    focus = pl.read_csv(RESULT/'scores.csv')
    check(dict(focus.group_by('origin').len().iter_rows())==
          dict(library=466,reconstructed=3,v3=10,l3=9)
          and focus['historical_167'].sum()==167 and focus['representative_130'].sum()==130,
          'score inventory')
    selected = focus.filter(pl.col('train_pick')&(pl.col('cohort')=='sz')).row(0,named=True)
    check(abs(selected['test_bp_vs_ioc']-selected['test_bp_vs_simple']-
          next(r['mean_bp'] for r in rows if r['scope']=='all' and r['split']=='comparison'
               and r['policy']=='bid_heavy' and (r['entry_ms'],r['ttl_s'],r['qty'])==MAIN))<1e-9,'control')
    files = [*RESULT.glob('*.csv'), RESULT/'inputs.json', *RESULT.parent.glob('*.py'),
             ROOT/'microbench/execution.py',BT/'src/hft_platform/fast_engine.py',
             WORK/'grid/base/p1_d1.json',ROOT/'validation/results/groups.csv']
    dump(RESULT/'checks.json',dict(tasks=sum(r['valid'] for r in info),
        scheduled=sum(r['scheduled'] for r in info),pairs=allp.height,
        marked=allp['marked'].sum(),inflight=int((allp['cancel_inflight_qty']>0).sum()),
        train=TRAIN,comparison=TEST,main=MAIN,profiles=PROFILES,capacity=CAPACITY,
        hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files}))
    print(stats)
    print(allp.height,'pairs verified')


if __name__=='__main__':
    run()
