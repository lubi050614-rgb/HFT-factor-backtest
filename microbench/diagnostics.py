"""Distinguish lower participation from better outcomes conditional on a positive fill."""
import numpy as np
import polars as pl
from hft_autofactor.eval.ic import spearman
from .protocol import OUT, TEST, TRAIN, PROFILES, HORIZONS, CACHE, SZ, dump
from .evaluate import block, cuts
from .report import read, at, enough, paired


def decompose(df):
    # Per-submission EV = P(any fill) * EV conditional on a fill.
    # The latter still includes the fraction actually filled.
    df = df.with_columns(
        pl.when((pl.col('fill')>0)&(pl.col('unpriced')==0)).then(
            pl.col('maker')/pl.col('fill')).alias('conditional'),
        pl.when((pl.col('fill_control')>0)&(pl.col('unpriced')==0)).then(
            pl.col('maker_control')/pl.col('fill_control')).alias('reference'))
    return df.with_columns(
        (pl.col('conditional')-pl.col('reference')).alias('delta'),
        (pl.col('fill')*(pl.col('conditional')-pl.col('reference'))).alias('quality'),
        ((pl.col('fill')-pl.col('fill_control'))*pl.col('reference')).alias('frequency'),
        (pl.col('fill')*pl.col('n')).round().cast(pl.Int64).alias('filled_count'))


def spaced(group, hits):
    """Apply a 901-second cooldown per symbol across both sides, even after a miss."""
    names = hits['name'].to_list()
    if not names:
        return {}
    from .execution import probes
    from .factors import features
    result = {n:{} for n in names}
    for code in (SZ if group=='sz' else ['159845']):
        blocks = [block(d,code,names,group) for d in TRAIN+TEST]
        lower,upper = cuts(blocks)
        for z in blocks:
            df = features(z.date,code)
            ts = df['ts_ms'].to_numpy()[probes(df)]
            for j,n in enumerate(names):
                side = hits['direction'][j]
                x = z.x[:,j]
                until = 0
                for i in np.flatnonzero(np.isfinite(x)&((x<lower[j])|(x>upper[j]))):
                    if ts[i]<until:
                        continue
                    d = side if x[i]>upper[j] else -side
                    y = z.labels[900,d,50,1000]
                    if not np.isfinite(y['maker'][i]):
                        continue
                    until = ts[i]+901000
                    phase = 'train' if z.date in TRAIN else 'test'
                    result[n].setdefault(phase,[]).append([y['maker'][i],y['fill'][i]])
    return result


def long_horizon(group,a,b):
    """Exploratory stress diagnostics. Both periods are used to define the watch list."""
    both = paired(enough(at(a,900)),enough(at(b,900)))
    hits = both.filter((pl.col('maker')>0)&(pl.col('maker_next')>0))
    spaced_scores = spaced(group,hits)
    raw = pl.read_parquet(CACHE/f'{group}_moments.parquet').filter(
        (pl.col('h')==900)&(pl.col('size')==1000)&(pl.col('delay')==50)&
        pl.col('date').is_in(TEST))
    results = []
    for row in hits.iter_rows(named=True):
        name = row['name']
        scores = raw.filter(pl.col('name')==name)
        total = scores['maker'].sum()
        n = scores['n_maker'].sum()
        def worst(key):
            z = scores.group_by(key).agg(pl.col('maker','n_maker').sum())
            options = [(total-v)/(n-c) for v,c in z.select('maker','n_maker').iter_rows() if n>c]
            return min(options) if options else None
        s = b.filter((pl.col('h')==900)&(pl.col('name')==name))
        train = a.filter((pl.col('h')==900)&(pl.col('name')==name))
        gap = {}
        for phase in ('train','test'):
            values = spaced_scores[name].get(phase,[])
            gap[phase+'_spaced_n'] = len(values)
            gap[phase+'_spaced_fills'] = int(sum(r[1] for r in values))
            gap[phase+'_spaced_ev'] = np.mean([r[0] for r in values]) if values else None
        results.append(dict(name=name,cohort=group,train=row['maker'],test=row['maker_next'],
            n=row['n_next'],fill=row['fill_next'],worst_drop_day=worst('date'),
            worst_drop_symbol=worst('code'),worst_profile=s['maker'].min(),
            worst_profile_fee29=s['maker_2.9'].min(),
            train_worst_profile=train['maker'].min(),
            train_worst_profile_fee29=train['maker_2.9'].min(),**gap))
    return results


def run():
    review = pl.read_csv(OUT/'review.csv')
    frames, scenario, counts, longer = [],[],{},[]
    for group in ['sz','iopv']:
        a,b = read(group,'train'),read(group,'test')
        longer.extend(long_horizon(group,a,b))
        for h in HORIZONS:
            for d,q in PROFILES:
                pair = paired(enough(at(a,h,d,q)),enough(at(b,h,d,q)))
                row = dict(cohort=group,h=h,delay=d,size=q,pairs=pair.height)
                for k in ['maker','taker','maker_gain','taker_gain','fill']:
                    x,y = pair[k].to_numpy(), pair[k+'_next'].to_numpy()
                    row[k+'_rank'] = spearman(x,y)
                    row[k+'_positive_both'] = int(((x>0)&(y>0)).sum())
                scenario.append(row)
        base = paired(decompose(at(a)),decompose(at(b)))
        cols = ['fill','fill_control','filled_count','conditional','reference','delta','quality',
                'frequency','maker','maker_gain']
        detail = base.select('name',*cols,*[k+'_next' for k in cols])
        frames.append(detail)
        ok = paired(enough(at(a)),enough(at(b)))
        # A prediction with the matched baseline only tests how much the cross-section
        # can be explained by instrument/side/time/spread composition.
        counts[group] = {k:spearman(ok[k].to_numpy(),ok['taker_next'].to_numpy())
                         for k in ('taker_control','taker','taker_gain')}
    filt = review.select('name','origin','review','cohort').join(pl.concat(frames),on='name')
    filt = filt.with_columns(((pl.col('review')=='maker_filter_only')&
        (pl.col('delta')>0)&(pl.col('delta_next')>0)&(pl.col('filled_count')>=30)&
        (pl.col('filled_count_next')>=30)).fill_null(False).alias('quality_watch'))
    resid = (filt['quality_next']+filt['frequency_next']-filt['maker_gain_next']).abs().max()
    if resid is None or resid>1e-5:
        raise ValueError('EV decomposition mismatch')
    filt.sort('cohort','name').write_csv(OUT/'maker_attribution.csv',float_precision=7)
    pl.DataFrame(scenario).write_csv(OUT/'persistence.csv',float_precision=7)
    pl.DataFrame(longer).write_csv(OUT/'watch900.csv',float_precision=7)
    dump(OUT/'control_ranks.json',counts)


if __name__=='__main__':
    run()
