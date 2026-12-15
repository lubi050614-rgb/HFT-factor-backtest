"""Cluster uncertainty by calendar date. Positive effects always favour the named candidate."""
import numpy as np
import polars as pl
from .build import RESULT,CONC,BASE,IO,NAMES,PRIMARY
from microbench.protocol import SEED

KEYS=['cohort','name','h','delay','size','cool']
SUM=['eligible','n','buys','priced','fills','qty','reject','ev','fee_load','reference',
     'ref_fill','move5','move_n','taker','tk_n']

def aggregate(table,keys):
    z=table.group_by(keys).agg(pl.col(SUM).sum())
    c=pl.col
    # Fail closed on unmarked exits, never silently value incomplete exits at zero.
    if z.filter(c('n')!=c('priced')).height:
        raise ValueError('unpriced maker fills, resolve before estimating EV')
    return z.with_columns(
        (c('n')/c('eligible')).alias('rate'),(c('ev')/c('eligible')).alias('per_probe'),
        (c('ev')/c('n')).alias('maker'),(c('fills')/c('n')).alias('fill'),
        (c('ev')/c('fills')).alias('conditional'),(c('reference')/c('ref_fill')).alias('matched_cond'),
        ((c('ev')-c('reference'))/c('n')).alias('gain'),
        (c('move5')/c('move_n')).alias('adverse5'),(c('taker')/c('tk_n')).alias('taker_ev'),
        *[((c('ev')-(fee-.9)*c('fee_load'))/c('n')).alias('fee'+str(fee)) for fee in [1.4,2.9]]
    ).with_columns(((c('conditional')-c('matched_cond'))*c('fill')).alias('quality')).sort(keys)

def write(table,path):
    table.with_columns(pl.col(pl.Float64).fill_nan(None)).write_csv(path,float_precision=8)

def holm(p):
    order=np.argsort(p)
    out=np.ones(len(p))
    out[order]=np.minimum(1.,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return out

def trials(ndays):
    rng=np.random.default_rng(SEED)
    boot=rng.multinomial(ndays,np.full(ndays,1/ndays),size=5000)
    if ndays<=13:
        signs=2*((np.arange(2**ndays)[:,None]>>np.arange(ndays))&1)-1
    else:
        signs=rng.choice([-1,1],size=(10000,ndays))
        signs[0]=1
    return boot,signs

def ratio(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)

def contrast(a,b,boot,signs):
    # Input axes are date, ETF, additive statistic.
    def metrics(m):
        ev,n,f,r,rf,e=m.T
        return np.array([ratio(ev,n),ratio(ev-r,n),ratio(ev,f),
                         ratio(ev-f*ratio(r,rf),n),ratio(ev,e)]).T
    def difference(x,y):
        return metrics(x) if y is None else metrics(x)-metrics(y)
    x=a.sum(axis=1)
    y=None if b is None else b.sum(axis=1)
    daily=difference(x,y)
    d=daily[:,0]
    valid=np.isfinite(d)
    v=np.nan_to_num(d)
    p=(signs@v>=v.sum()-1e-11).mean()
    q=np.nan_to_num(daily[:,3])
    pq=(signs@q>=q.sum()-1e-11).mean()
    total=difference(x.sum(0),None if y is None else y.sum(0))
    res=difference(boot@x,None if y is None else boot@y)
    def interval(i):
        col=res[:,i]
        return np.nanquantile(col,[.025,.975]) if np.isfinite(col).any() else [np.nan]*2
    lo,hi=interval(0)
    qlo,qhi=interval(3)
    def leave(axis):
        one=a.sum(axis)
        other=None if b is None else b.sum(axis)
        v=difference(one.sum(0)-one,None if other is None else other.sum(0)-other)[:,0]
        return np.nanmin(v) if np.isfinite(v).any() else np.nan
    return dict(delta=total[0],lo=lo,hi=hi,delta_gain=total[1],delta_cond=total[2],
                delta_quality=total[3],qlo=qlo,qhi=qhi,delta_per_probe=total[4],
                valid_days=int(valid.sum()),positive_days=int((d>0).sum()),daily_mean=np.nanmean(d) if valid.any() else np.nan,
                p_daily=p,p_quality=pq,quality_days=int(np.isfinite(daily[:,3]).sum()),
                drop_date_min=leave(1),drop_code_min=leave(0))

def study(blocks,out=RESULT):
    singles=pl.col('name').str.starts_with('single/')
    isolated=aggregate(blocks.filter(singles),KEYS).with_columns(pl.col('name').str.slice(7))
    write(isolated,out/'singles.csv')
    blocks=blocks.filter(~singles)
    summary=aggregate(blocks,KEYS)
    variants=pl.col('name').str.starts_with('variant/')
    write(summary.filter(~variants),out/'summary.csv')
    base=blocks.filter((pl.col('delay')==50)&(pl.col('size')==1000)&~pl.col('cool'))
    for key in ['date','code']:
        write(aggregate(base.filter(~variants),['cohort','name','h',key]),out/(key+'.csv'))
    g=pl.read_csv(RESULT/'groups.csv')
    keep=dict(g.select('name','keep').iter_rows())
    leader=dict(g.select('name','representative').iter_rows())
    comparisons=[]
    increments=[]
    for (cohort,),sub in base.partition_by('cohort',as_dict=True).items():
        nd,nc=sub['date'].n_unique(),sub['code'].n_unique()
        trials_args=trials(nd)
        def matrix(frame):
            return frame.sort('date','code').select('ev','n','fills','reference','ref_fill','eligible').to_numpy().reshape(nd,nc,6)
        data={k:matrix(df) for (k,),df in sub.partition_by('name',as_dict=True).items()}
        def compare(u,v):
            return contrast(data[u],None if v is None else data[v],*trials_args)
        pairs=[(name,None) for name,h,sign in PRIMARY]+[
            ('core','raw155'),('core',CONC),('side_core',CONC),('confirm_core',CONC)]
        if cohort=='aux':
            pairs.extend([('extended','raw167'),('extended','core'),('raw167','raw155'),
                          ('extended',CONC),('side_extended',CONC),('confirm_extended',CONC)])
        for u,v in pairs:
            comparisons.append(dict(cohort=cohort,arm=u,baseline=v or 'zero',**compare(u,v)))
        arm='extended' if cohort=='aux' else 'core'
        rows=[]
        for name in (NAMES if cohort=='aux' else BASE):
            alt='variant/'+name
            u,v=(arm,alt) if keep[name] else (alt,arm)
            rows.append(dict(cohort=cohort,name=name,representative=leader[name],
                             test='leave_one_out' if keep[name] else 'add_back',
                             n_with=int(data[u][:,:,1].sum()),n_without=int(data[v][:,:,1].sum()),**compare(u,v)))
        for row,adj,qadj in zip(rows,holm([r['p_daily'] for r in rows]),holm([r['p_quality'] for r in rows])):
            row['holm']=adj
            row['holm_quality']=qadj
        increments.extend(rows)
    write(pl.DataFrame(comparisons),out/'comparisons.csv')
    inc=pl.DataFrame(increments).sort(['cohort','delta'],descending=[False,True])
    write(inc,out/'increments.csv')
    if 'aux' in inc['cohort']:
        dual=inc.filter(pl.col('cohort')=='new').join(
            inc.filter(pl.col('cohort')=='aux'),on='name',suffix='_aux')
        # Exploratory consistency screen. No membership change or portfolio refit.
        checks=['delta','delta_quality','drop_date_min','drop_code_min']
        dual=dual.with_columns(pl.all_horizontal([pl.col(k+suffix)>0 for k in checks
                               for suffix in ('','_aux')]).alias('consistent'))
        write(dual.sort(['consistent','delta'],descending=True),out/'cross_check.csv')

if __name__=='__main__':
    from .build import check
    from microbench.protocol import DAYS
    for date in DAYS: check(date)
    study(pl.read_parquet(RESULT/'blocks.parquet'))
