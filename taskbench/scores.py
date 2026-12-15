"""Train one action rule per factor. No price RankIC or test outcome enters fitting."""
import json
import warnings
import numpy as np
import polars as pl
from .tasks import (MAIN,PROFILES,CAPACITY,RESULT,STORE,DAYS,TRAIN,TEST,CACHE,OUT,SZ,
                    ROOT,guard,record,sha,dump)
from microbench.evaluate import matched

RULES = ('only_low','only_high','avoid_low','avoid_high')
FOCUS = ('depth5_delta_120s','fullbook_imb_zvel_neg_extreme_15s','conc_imb_z_300s')


def tails(x,train):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        cuts = np.nanquantile(np.where(np.isfinite(x[train]),x[train],np.nan),[.05,.95],axis=0)
    return cuts


def masks(x,lo,hi):
    valid = np.isfinite(x)
    low,high = valid&(x<lo),valid&(x>hi)
    # Without a valid decision feature the strategy uses the immediate IOC.
    return low,high,valid&~low,valid&~high


def choose(gates,delta,train):
    val = np.where(train,delta,0.)
    score = np.array([val@g for g in gates])
    choice = score.argmax(axis=0)
    return choice,np.logical_or.reduce([g&(choice==i) for i,g in enumerate(gates)])


def cohort_data(cohort,info,inventory):
    members = inventory.filter(pl.col('cohort')==cohort)
    names = members['name'].to_list()
    blocks = []
    for code in (SZ if cohort=='sz' else ('159845',)):
        for date in DAYS:
            guard('legacy',[date])
            meta = info[date,code]
            folder = STORE/date/code
            for f,h in meta['hashes'].items():
                if sha(folder/(f+'.parquet'))!=h:
                    raise ValueError('stale labels')
            z = pl.read_parquet(folder/'features.parquet')
            scores = 'scores' if cohort=='sz' else 'supplement'
            path = CACHE/scores/f'{date}_{code}.parquet'
            if sha(path)!=meta[scores]:
                raise ValueError('stale factors')
            x = pl.read_parquet(path,columns=['ts_ms',*names])
            if not z['ts_ms'].is_in(x['ts_ms'].implode()).all():
                raise ValueError('missing factor snapshots')
            x = z.join(x,on='ts_ms',how='left',validate='1:1',maintain_order='left')
            if cohort=='sz':
                extra = [k for k in z.columns if k.startswith('l3_')]
            else:
                extra = []
            pairs = pl.read_parquet(folder/'pairs.parquet')
            labels = {}
            for profile in PROFILES:
                p = pairs.filter((pl.col('entry_ms')==profile[0])&(pl.col('ttl_s')==profile[1])
                                 &(pl.col('target_qty')==profile[2]))
                if not p['task_id'].equals(z['task_id']):
                    raise ValueError('task mismatch')
                labels[profile] = p
            blocks.append((date,code,x.select(names+extra).to_numpy(),z,labels))
    return names+extra,blocks


def rule_stats(m,y):
    return (y@m)/len(y)


def overlay(gates,simple,y,train,test):
    # Leave the simple policy unchanged outside the training-defined tails.
    # Test an extra veto of posting, or an extra switch from IOC to posting.
    switches = [gate & (simple[:,None]==value) for value in (True,False) for gate in gates[:2]]
    gain = y*np.where(simple,-1.,1.)
    supports = np.array([s[train].sum(0) for s in switches])
    values = np.array([gain[train]@s[train]/train.sum() for s in switches])
    ok = supports>=100
    selected = np.where(ok,values,-np.inf).argmax(0)
    active = ok.any(0)&(np.max(np.where(ok,values,-np.inf),axis=0)>0)
    picks = np.logical_or.reduce([s & (active&(selected==i)) for i,s in enumerate(switches)])
    return dict(overlay=np.where(active,np.array(['veto_low','veto_high','add_low','add_high'])[selected],'none'),
                overlay_train_bp=rule_stats(picks[train],gain[train]),
                overlay_test_bp=rule_stats(picks[test],gain[test]),
                overlay_test_n=picks[test].sum(0))


def fit(cohort,info,inventory,groups):
    names,blocks = cohort_data(cohort,info,inventory)
    dates,codes,x,z,labels = zip(*blocks)
    x = np.vstack(x)
    date = np.concatenate([np.repeat(d,len(b)) for d,b in zip(dates,z)])
    code = np.concatenate([np.repeat(c,len(b)) for c,b in zip(codes,z)])
    train = np.isin(date,TRAIN)
    test = np.isin(date,TEST)
    pre = pl.concat(z)
    basic = (pre['l3_imb'].to_numpy()>0)
    profiles = {profile:pl.concat([v[profile] for v in labels]) for profile in PROFILES}
    y = profiles[MAIN]['delta_bp'].to_numpy()
    if not np.isfinite(y).all():
        raise ValueError('unpriced tasks require explicit bounds')
    cuts = {}
    gates = [np.zeros(x.shape,dtype=bool) for _ in RULES]
    for c in sorted(set(code)):
        subset = code==c
        lo,hi = tails(x,train&subset)
        for a,b in zip(gates,masks(x[subset],lo,hi)):
            a[subset] = b
        cuts[c] = np.vstack([lo,hi])
    choice,action = choose(gates,y,train)
    # Fixed simple policies: never wait, always post, or post only under bid-heavy imbalance.
    controls = np.column_stack([np.zeros(len(y),bool),np.ones(len(y),bool),basic])
    baseline = int(rule_stats(controls[train],y[train]).argmax())
    simple = controls[:,baseline]
    extra_action = overlay(gates,simple,y,train,test)
    del gates
    train_gain = rule_stats(action[train],y[train])-np.mean(simple[train]*y[train])
    # Only the upper and lower tails count as evidence for an action switch.
    support = np.minimum(action[train].sum(0),(~action[train]&np.isfinite(x[train])).sum(0))
    qualified = support>=100
    if not qualified.any():
        raise ValueError('insufficient switches')
    winner = int(np.argmax(np.where(qualified,train_gain,-np.inf)))
    # Score each date against an equal-coverage random switch within matched opportunity sets.
    # Matching uses local pre-decision time, spread and book imbalance, never arrival queue.
    residual = np.empty(len(y))
    for d in DAYS:
        for c in set(code):
            keep = (date==d)&(code==c)
            group = (pre['ts_ms'].to_numpy()[keep]//1800000*100+
                     np.minimum(3,pre['l3_spread_ticks'].to_numpy()[keep]).astype(int)*10+
                     np.digitize(pre['l3_imb'].to_numpy()[keep],[-.5,0,.5]))
            residual[keep] = y[keep]-matched(y[keep],group)
    by_date = np.array([rule_stats(action[date==d],y[date==d])-
                        np.mean(simple[date==d]*y[date==d]) for d in TEST])
    source = dict(inventory.select('name','origin').iter_rows())
    summary = dict(name=names,origin=[source.get(n,'l3') for n in names],cohort=cohort,
        historical_167=[n in groups for n in names],representative_130=[groups.get(n,False) for n in names],
        rule=np.array(RULES)[choice],simple=['ioc','post','bid_heavy'][baseline],
        train_switch_support=support,qualified=qualified,train_pick=np.arange(len(names))==winner,
        observed=np.isfinite(x[test]).sum(0),test_tasks=int(test.sum()),train_gain_bp=train_gain,
        test_post_share=action[test].mean(0),test_bp_vs_ioc=rule_stats(action[test],y[test]),
        test_bp_vs_simple=rule_stats(action[test],y[test])-np.mean(simple[test]*y[test]),
        test_bp_vs_matched=rule_stats(action[test],residual[test]),positive_days=(by_date>0).sum(0),
        worst_day_bp=by_date.min(0))
    for profile,key in zip(PROFILES,('main','ttl5','latency20')):
        p = profiles[profile]
        dy = p['delta_bp'].to_numpy()[test]
        if not np.isfinite(dy).all():
            raise ValueError('missing costs')
        summary[key+'_bp_vs_simple'] = rule_stats(action[test],dy)-np.mean(simple[test]*dy)
        if profile==MAIN:
            extra = ((p['policy_left'].to_numpy()>0).astype(int)-(p['base_left'].to_numpy()>0))[test]
            summary['extra_incomplete_vs_ioc'] = extra@action[test].astype(np.int64)
            summary['marked_switches'] = p['marked'].to_numpy()[test].astype(np.int64)@action[test].astype(np.int64)
            summary['vs_wait_same_triggers_bp'] = rule_stats(action[test],p['passive_vs_wait_bp'].to_numpy()[test])
    rows = pl.DataFrame(dict(**summary,**extra_action))
    # Save the trained rule and actions for reproduction and stateful replay.
    thresholds = []
    for c,v in cuts.items():
        thresholds.append(pl.DataFrame(dict(code=c,name=names,lo=v[0],hi=v[1],rule=np.array(RULES)[choice])))
    pl.concat(thresholds).fill_nan(None).write_csv(RESULT/f'{cohort}_thresholds.csv')
    decisions = pre.select('task_id').with_columns(date=pl.Series(date),code=pl.Series(code),
                    selected=pl.Series(action[:,winner]),simple=pl.Series(simple))
    decisions.write_parquet(STORE/f'{cohort}_actions.parquet')
    print(cohort,rows.filter(pl.col('train_pick')).to_dicts(),flush=True)
    return rows


def run():
    record('sell_factor_scores','legacy',DAYS,fit=TRAIN,comparison=TEST)
    info = {(m['date'],m['code']):m for m in json.loads((RESULT/'inputs.json').read_text())}
    inv = pl.read_csv(OUT/'review.csv',columns=['name','origin','cohort'])
    groups = dict(pl.read_csv(ROOT/'validation/results/groups.csv').select('name','keep').iter_rows())
    df = pl.concat([fit(cohort,info,inv,groups) for cohort in ('sz','iopv')])
    if (df['name'].n_unique()!=len(df) or df.filter(~pl.col('origin').is_in(['l3','v3'])).height!=469
            or df['historical_167'].sum()!=167 or df['representative_130'].sum()!=130):
        raise ValueError('inventory drift')
    df.write_csv(RESULT/'scores.csv')
    df.filter(pl.col('name').is_in(FOCUS)|pl.col('train_pick')).write_csv(RESULT/'focus.csv')


if __name__=='__main__':
    run()
