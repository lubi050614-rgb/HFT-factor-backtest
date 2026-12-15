"""Aggregate paired errors, rank transfer, matched controls and full inventory."""
import json
import numpy as np
import polars as pl
from hft_autofactor.eval.ic import spearman
from .protocol import OUT, PROFILES, HORIZONS, TEST, SEED, dump


def read(mode,suffix):
    return pl.read_csv(OUT/f'{mode}_{suffix}.csv',schema_overrides={'name':pl.String})


def at(df,h=60,delay=50,size=1000):
    return df.filter((pl.col('h')==h)&(pl.col('delay')==delay)&(pl.col('size')==size))


def mean(df,col):
    return df[col].mean()


def enough(df):
    return df.filter((pl.col('n')>=100)&(pl.col('days')==4))


def paired(a,b):
    return a.join(b,on='name',suffix='_next').sort('name')


def compare(mode):
    a,b = read(mode,'train'),read(mode,'test')
    daily = read(mode,'daily')
    legacy = read(mode,'legacy')
    v = {}
    for h in HORIZONS:
        for delay,size in PROFILES:
            base = enough(at(b,h,delay,size))
            pair = paired(enough(at(a,h,delay,size)),base)
            stats = {k:mean(base,k) for k in ('old_ae','mid_fee_ae','snap_ae','lag_ae','old',
                'mid_fee','snap','taker','maker','maker_gain','taker_gain','fill','qty','move5',
                'mark5','unpriced','gtx_reject','taker_2.9','maker_2.9')}
            stats.update(n=base.height,paired=pair.height)
            for key in ['taker','maker','maker_gain','taker_gain','old','snap']:
                stats[key+'_positive'] = int((base[key]>0).sum())
            for target in ['taker','maker']:
                future = pair[target+'_next'].to_numpy()
                stats[target+'_forecast'] = {k:dict(
                    mae=float(np.mean(abs(pair[k].to_numpy()-future))),
                    rank_ic=spearman(pair[k].to_numpy(),future))
                    for k in ('old','mid_fee','snap',target)}
            v[f'h{h}_d{delay}_q{size}'] = stats
    chosen = enough(at(a)).join(legacy,on='name').with_columns(
        pl.col('train_ic').abs().alias('abs_ic'))
    nxt = at(b)
    top = {}
    for key in ('abs_ic','train_best','old','snap','taker','maker','maker_gain'):
        picks = chosen.drop_nulls(key).sort([key,'name'],descending=[True,False]).head(10)
        actual = nxt.filter(pl.col('name').is_in(picks['name'].to_list()))
        top[key] = dict(names=picks['name'].to_list(),scored=actual['taker'].count(),
                        **{k:mean(actual,k) for k in ('taker','maker','maker_gain','taker_gain')})
    days = {}
    # Paired day blocks retain all cross-sectional dependence.
    for day in TEST:
        dd = daily.filter((pl.col('date').cast(pl.String)==day)&pl.col('name').is_in(
            chosen['name'].to_list())).drop_nulls(['old_ae','snap_ae'])
        days[day] = {k:mean(dd,k) for k in ('old_ae','mid_fee_ae','snap_ae','maker','taker')}
    interval = {}
    for key in ('old_ae','mid_fee_ae'):
        diff = np.array([d[key]-d['snap_ae'] for d in days.values()])
        boot = np.random.default_rng(SEED).choice(diff,size=(5000,len(diff))).mean(1)
        interval[key] = dict(mean=float(diff.mean()),lo=float(np.quantile(boot,.025)),
                             hi=float(np.quantile(boot,.975)))
    pair = paired(chosen,nxt).drop_nulls(['taker_next','maker_next','train_best'])
    original = {k:dict(mae=float((pair[k]-pair['taker_next']).abs().mean()),
                       rank=spearman(pair[k].to_numpy(),pair['taker_next'].to_numpy()))
                for k in ('train_best','train_combined','old','snap','taker')}
    return dict(scenarios=v,top10=top,daily=days,mae_improvement=interval,original=original)


def review():
    manifest = json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    supp = json.loads((OUT/'supplement.json').read_text(encoding='utf8'))['factors']
    manifest.update(supp)
    out = []
    for mode in ('sz','iopv'):
        daily = read(mode,'daily').filter(pl.col('date').cast(pl.String).is_in(TEST))
        repeat = daily.group_by('name').agg(*[
            (pl.col(k)>0).sum().alias(k+'_positive_days') for k in ('maker_gain','maker','taker')])
        df = paired(at(read(mode,'train')),at(read(mode,'test'))).join(repeat,on='name')
        df = df.join(read(mode,'legacy'),on='name')
        for row in df.iter_rows(named=True):
            name = row['name']
            label = 'no_positive_edge'
            if min(row['days'],row['days_next'])<4 or min(row['n'],row['n_next'])<100:
                label = 'insufficient'
            elif min(row['maker'],row['maker_next'])>0 and row['maker_positive_days']>=3:
                label = 'maker_candidate'
            elif min(row['taker'],row['taker_next'])>0 and row['taker_positive_days']>=3:
                label = 'taker_candidate'
            elif min(row['maker_gain'],row['maker_gain_next'])>0 and row['maker_gain_positive_days']>=3:
                label = 'maker_filter_only'
            out.append(dict(name=name,origin=manifest[name]['origin'],cohort=mode,review=label,
                train_rank_ic=row['train_ic'],test_rank_ic=row['test_ic'],legacy_best=row['test_best'],
                legacy_combined=row['test_combined'],train_maker=row['maker'],train_taker=row['taker'],
                train_gain=row['maker_gain'],positive_gain_days=row['maker_gain_positive_days'],
                **{k:row[k+'_next'] for k in ('symbols','days','n','direction','mid','old','snap','taker',
                    'maker','maker_control','maker_gain','fill','qty','move5','mark5','unpriced')}))
    frame = pl.DataFrame(out,infer_schema_length=None)
    if frame.height!=len(manifest) or frame['name'].n_unique()!=len(manifest):
        raise ValueError('missing or duplicate factor')
    frame.sort('cohort','review','name').write_csv(OUT/'review.csv',float_precision=7)
    sh = enough(at(read('sh','test')))
    stats = dict(sz=compare('sz'),iopv=compare('iopv'),
                 sh=dict(n=len(sh),snap=mean(sh,'snap'),old=mean(sh,'old'),
                         positive=int((sh['snap']>0).sum())))
    dump(OUT/'comparison.json',stats)
    print(frame.group_by('cohort','origin','review').len().sort('cohort','origin','review').rows())


if __name__=='__main__':
    review()
