"""Matched task comparisons. Keep the same decision IDs across actions and frequency tests."""
import json
import numpy as np
import polars as pl
from .split import (CACHE,DIR,SIZE,POLICIES,DAYS,REF,TRAIN,TEST,RATE,RESULT,record,guard,sha,dump)
from .split_flow import net,routing


def verify(frame,policies):
    base = frame.filter(pl.col('policy')=='once')
    if set(frame['policy'])!=set(policies) or base['task_id'].n_unique()!=len(base):
        raise ValueError('incomplete or duplicate panel')
    for key in policies:
        a = frame.filter(pl.col('policy')==key)
        if not a.select(base.columns[:10]).equals(base.select(base.columns[:10])):
            raise ValueError('task order or inputs differ')
    if frame['sent'].min()!=1 or frame['active'].max() or frame['last_report_ms'].max()>6000:
        raise ArithmeticError('unsupported missing or unfinished reports')
    outstanding = np.full(len(frame),SIZE)
    for key in ('first','post','mid','last'):
        q = frame[key+'_qty'].to_numpy()
        target = frame[key+'_target'].to_numpy()
        if np.any((q<0)|(q>target)|(target>outstanding)):
            raise ArithmeticError('child exceeds remaining inventory')
        outstanding -= q
    value = frame['value_raw'].to_numpy()
    if np.any(value < (SIZE-outstanding)*frame['limit_raw'].to_numpy()):
        raise ArithmeticError('violates limit')
    left,pnl = net(frame)
    if not np.array_equal(left,outstanding) or not np.isfinite(pnl).all():
        raise ArithmeticError('share or mark mismatch')
    total = value/10000*(1-RATE)+left*frame['end_mid'].to_numpy()
    np.testing.assert_allclose(pnl,(total/size_ref(frame)-1)*1e4,atol=1e-8)
    return frame.with_columns(left=pl.Series(left),net_bp=pl.Series(pnl),net_value=pl.Series(total))


def size_ref(p):
    return SIZE*p['ref_px'].to_numpy()


def compare(g,scope,period):
    arms = {k[0]:a for k,a in g.partition_by('policy',as_dict=True).items()}
    baseline,once = arms['retry'],arms['once']
    rows = []
    for key,z in arms.items():
        if not z['task_id'].equals(baseline['task_id']):
            raise ValueError('not paired')
        net = z['net_bp'].to_numpy()
        left = z['left'].to_numpy()
        diff = net-baseline['net_bp'].to_numpy()
        cash = z['net_value'].to_numpy()-baseline['net_value'].to_numpy()
        risk = (left-baseline['left'].to_numpy())/SIZE
        bleft = baseline['left'].to_numpy()
        both = (left==0)&(bleft==0)
        other = arms.get(key.replace('_post','_wait')) if key in ('half_post','depth_post') else None
        t = np.where(left>0,6000,z['last_report_ms'].to_numpy())
        early = (z['first_qty']+z['post_qty']+z['mid_qty']).to_numpy()
        rows.append(dict(period=period,scope=scope,policy=key,tasks=len(z),
                         mean_first=z['first_qty'].mean(),mean_passive=z['post_qty'].mean(),
                         mean_orders=z['orders'].mean(),mean_cancel=z['cancel_requested'].mean(),
                         reject_events=z['rejects'].sum(),inflight=z['cancel_fills'].sum(),
                         before_last_unfinished=int((early<SIZE).sum()),
                         unfinished=int((left>0).sum()),left_qty=int(left.sum()),
                         mean_capped_ms=t.mean(),p95_capped_ms=np.quantile(t,.95),
                         vs_once_bp=np.mean(net-once['net_bp'].to_numpy()),
                         vs_retry_bp=diff.mean(),vs_retry_mean_cny=cash.mean(),
                         both_done=int(both.sum()),both_done_bp=diff[both].mean() if both.any() else None,
                         extra_fail=int(((left>0)&(bleft==0)).sum()),
                         avoided_fail=int(((left==0)&(bleft>0)).sum()),
                         marked_contribution_bp=np.where(both,0,diff).mean(),
                         losing_tail_bp=np.sort(diff)[:max(1,int(np.ceil(len(diff)*.01)))].mean(),
                         vs_retry_total_cny=cash.sum(),positive=int((diff>1e-8).sum()),
                         negative=int((diff< -1e-8).sum()),p01_vs_retry_bp=np.quantile(diff,.01),
                         worst_vs_retry_bp=diff.min(),
                         penalty5_bp=np.mean(diff-5*risk),penalty20_bp=np.mean(diff-20*risk),
                         vs_wait_bp=None if other is None else np.mean(net-other['net_bp'].to_numpy())))
    return rows


def run():
    record('split_verify','legacy',DAYS)
    record('split_verify','basket',[REF])
    rule = json.loads((DIR/'rule.json').read_text())
    if tuple(rule['fit'])!=TRAIN:
        raise ValueError('training scope drift')
    summary,daily,blocks,hashes = [],[],[],{}
    for date in (REF,*DAYS):
        guard('basket' if date==REF else 'legacy',[date])
        for scope in (('creation',) if date==REF else ('dense','sparse')):
            path = CACHE/f'{date}_{scope}.parquet'
            hashes[path.name] = sha(path)
            if scope=='dense' and date in TRAIN and rule['hashes'][date]!=hashes[path.name]:
                raise ValueError('fit inputs changed')
            p = pl.read_parquet(path)
            policies = POLICIES
            if date in TEST:
                extra = CACHE/f'{date}_{scope}_trained.parquet'
                trained = pl.read_parquet(extra)
                pre = pl.read_parquet(CACHE/f'{date}_flow.parquet')
                if scope=='sparse':
                    pre = pre[::8]
                if not trained['task_id'].equals(pre['task_id']):
                    raise ValueError('rule alignment')
                np.testing.assert_equal(trained['first_target'].to_numpy(),
                    np.where(routing(pre,rule['rule']),SIZE//2,SIZE))
                hashes[extra.name] = sha(extra)
                hashes[date+'_flow.parquet'] = sha(CACHE/f'{date}_flow.parquet')
                p = pl.concat([p,trained])
                policies += ('trained',)
            if set(p['scope'])!={scope} or set(p['date'])!={date}:
                raise ValueError('mixed dates')
            p = verify(p,policies)
            if scope=='creation':
                once = p.filter(pl.col('policy')=='once')
                if len(once)!=7 or (once['value_raw']!=once['base_value_raw']).any() or once['left'].sum():
                    raise ArithmeticError('creation sell parity')
                p.write_csv(DIR/'creations.csv')
            daily.extend(compare(p,scope,date))
            blocks.append(p.with_columns(period=pl.lit('reference' if date==REF else
                                     'fit' if date in TRAIN else 'comparison')))
    frame = pl.concat(blocks)
    for (period,scope),g in frame.partition_by(['period','scope'],as_dict=True).items():
        summary.extend(compare(g,scope,period))
        if scope=='dense':
            sparse = frame.filter((pl.col('scope')=='sparse')&(pl.col('period')==period))
            subset = g.filter(pl.col('task_id').is_in(sparse['task_id'].unique().implode()))
            if len(sparse)!=len(subset):
                raise ValueError('frequency comparison mismatch')
            summary.extend(compare(subset,'dense_shared',period))
    # Independent regression against the earlier one-shot IOC stress benchmark.
    original = pl.read_csv(RESULT/'capacity.csv').filter(pl.col('policy')=='simple')
    for d in TEST:
        previous = original.filter(pl.col('date')==int(d)).row(0,named=True)
        current = next(r for r in daily if r['scope']=='dense' and r['period']==d
                       and r['policy']=='once')
        if (current['unfinished'],current['tasks'])!=(previous['ioc_incomplete'],previous['paired']):
            raise ArithmeticError('one-shot account baseline drift')
    pl.DataFrame(summary).write_csv(DIR/'summary.csv')
    pl.DataFrame(daily).write_csv(DIR/'daily.csv')
    frame.write_parquet(CACHE/'checked.parquet')
    hashes['checked.parquet'] = sha(CACHE/'checked.parquet')
    dump(DIR/'checks.json',dict(arms=len(frame),raw=hashes,
         code={p.name:sha(p) for p in DIR.parent.glob('split*.py')},
         results={p.name:sha(p) for p in DIR.iterdir() if p.name!='checks.json'}))
    print('verified',len(frame),'task paths')


if __name__=='__main__':
    run()
