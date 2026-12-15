"""Frozen-direction comparisons. Units are bp per equal-sized decision, not portfolio returns."""
from dataclasses import dataclass
import json
import warnings
import numpy as np
import polars as pl
from numba import njit
from hft_autofactor.explore.dev_audit import DevTestAuditLog
from .execution import probes
from .factors import features
from .protocol import CACHE, OUT, TRAIN, TEST, DAYS, SZ, HORIZONS, PROFILES, TAIL, FEE, guard


@njit(cache=True)
def ranks(a):
    ind = a.argsort()
    r = np.empty(len(a))
    k = 0
    while k<len(a):
        j = k+1
        while j<len(a) and a[ind[k]]==a[ind[j]]:
            j += 1
        r[ind[k:j]] = (k+j-len(a))/2
        k = j
    return r


@njit(cache=True)
def ics(x,y):
    out = np.full(x.shape[1],np.nan)
    for j in range(x.shape[1]):
        v = x[:,j]
        mask = np.isfinite(v)&np.isfinite(y)
        if mask.sum()<2:
            continue
        a,b = ranks(v[mask]),ranks(y[mask])
        denom = np.sqrt((a*a).sum()*(b*b).sum())
        if denom>0:
            out[j] = (a*b).sum()/denom
    return out


def net(entry, exit_px, side, fee=FEE):
    """Per entered yuan, actual commission on both legs, reciprocal shorts avoided."""
    return (exit_px/entry-1)*side*1e4 - fee*(1+exit_px/entry)


def matched(y, stratum):
    """Exact expected mean of a uniform, equal-count random filter in each cell."""
    _,k = np.unique(stratum,return_inverse=True)
    ok = np.isfinite(y)
    num = np.bincount(k[ok],weights=y[ok],minlength=k.max()+1)
    den = np.bincount(k[ok],minlength=len(num))
    return (num/np.maximum(den,1))[k]


@dataclass
class Block:
    date: str
    code: str
    x: np.ndarray
    labels: dict
    ic: dict


def block(date,code,names,mode):
    guard(date)
    df = features(date,code)
    ids = probes(df)
    path = CACHE/('supplement' if mode=='iopv' else 'scores')/f'{date}_{code}.parquet'
    z = pl.read_parquet(path,columns=['ts_ms',*names])
    if not df['ts_ms'].equals(z['ts_ms']):
        raise ValueError('score key mismatch')
    x = z.drop('ts_ms').to_numpy()[ids]
    t = df['ts_ms'].to_numpy()
    start = t[ids]
    bid,ask = [df[k+'_px'].to_numpy() for k in ('bid1','ask1')]
    bucket = start//1800000*10 + np.clip(np.rint((ask[ids]-bid[ids])*1000),1,3).astype(int)
    ic, labels = {},{}
    groups = {}
    if mode!='sh':
        tab = pl.read_parquet(CACHE/'execution'/f'{date}_{code}.parquet')
        for key,g in tab.partition_by(['delay_ms','size','side'],as_dict=True).items():
            if not np.array_equal(g['ts_ms'].to_numpy(),start):
                raise ValueError('execution key mismatch')
            groups[key] = {c:g[c].to_numpy() for c in g.columns}
    for h in HORIZONS:
        end = t.searchsorted(start+h*1000).clip(max=len(t)-1)
        allowed = start+1000*h+max(p[0] for p in PROFILES)<np.where(start<46800000,41400000,53820000)
        r = np.where(allowed,df[f'fwd_mid_ret_{h}s'].to_numpy()[ids]*1e4,np.nan)
        ic[h] = ics(x,r)
        for side in [1,-1]:
            op,cl = (ask,bid) if side==1 else (bid,ask)
            snap = net(op[ids],cl[end],side)
            # Alternative snapshot proxy with one-quote latency on both legs.
            e1 = t.searchsorted(t[ids+1]+h*1000).clip(max=len(t)-1)
            lag = net(op[ids+1],cl[e1],side)
            lag[(t[e1]<46800000)!=(start<46800000)] = np.nan
            for profile in (PROFILES if mode!='sh' else PROFILES[:1]):
                allowed_y = np.isfinite(r)&(op[ids]>0)&(cl[end]>0)
                y = dict(mid=r*side,old=r*side-6,mid_fee=r*side-2*FEE,snap=snap,lag=lag)
                if groups:
                    g = groups[(*profile,side)]
                    size = profile[1]
                    vol = g['filled']
                    tk = net(g['entry_px'],g['tk_exit'+str(h)],side)
                    mk = net(g['limit_px'],g['mk_exit'+str(h)],side)
                    taker = tk*g['entry_qty']/size
                    maker = np.where(vol>0,mk*vol/size,0.)
                    y.update(taker=taker,maker=maker,fill=(vol>0).astype(float),
                             qty=vol/size,gtx_reject=(g['queue']<0).astype(float),
                             mark5=g['mark5'],move5=g['move5'],mark30=g['mark30'],
                             first_ms=g['wait_ms'],cash_edge=mk,tk_ratio=g['entry_qty']/size,
                             tk_incomplete=(g['entry_qty']!=size).astype(float),
                             maker_fee_load=np.where(vol>0,vol/size*(1+g['mk_exit'+str(h)]/g['limit_px']),0.),
                             taker_fee_load=g['entry_qty']/size*(1+g['tk_exit'+str(h)]/g['entry_px']))
                    for key in ('maker','taker','fill'):
                        clean = np.where(allowed_y,y[key],np.nan)
                        y[key+'_control'] = np.where(np.isfinite(clean),matched(clean,bucket),np.nan)
                    for key in ('old','mid_fee','snap','lag'):
                        y[key+'_ae'] = abs(y[key]-taker)
                    y['unpriced'] = (~np.isfinite(maker)|~np.isfinite(taker)).astype(float)
                    # Hold paired comparisons to the same finite outcomes.
                    common = np.isfinite(taker)&np.isfinite(maker)&np.isfinite(snap)
                    for key in ('old','mid_fee','snap','old_ae','mid_fee_ae','snap_ae',
                                'maker','taker','maker_control','taker_control'):
                        y[key] = np.where(common,y[key],np.nan)
                labels[h,side,*profile] = {k:np.where(allowed_y,v,np.nan) for k,v in y.items()}
    return Block(date,code,x,labels,ic)


def moments(values, triggers):
    """Accumulate sufficient statistics by factor for independently reusable probes."""
    a = np.column_stack(list(values.values()))
    valid = np.isfinite(a)
    a[~valid] = 0.
    m = triggers.T.astype(float)
    sums, counts = m@a, m@valid.astype(float)
    return {key:(sums[:,j],counts[:,j]) for j,key in enumerate(values)}


def cuts(blocks):
    pool = np.concatenate([b.x for b in blocks if b.date in TRAIN])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanquantile(np.where(np.isfinite(pool),pool,np.nan),[TAIL,1-TAIL],axis=0)


def average(arr):
    a = np.array(arr)
    n = np.isfinite(a).sum(0)
    return np.nansum(a,axis=0)/np.where(n,n,np.nan)


def score(blocks,names,mode):
    signs = {h:np.sign(average([b.ic[h] for b in blocks if b.date in TRAIN])) for h in HORIZONS}
    limits = {code:cuts([b for b in blocks if b.code==code]) for code in {b.code for b in blocks}}
    frames = []
    for b in blocks:
        lo,hi = limits[b.code]
        for (h,side,delay,size),values in b.labels.items():
            sign = signs[h]*side
            mask = np.isfinite(b.x)&(((sign>0)&(b.x>hi))|((sign<0)&(b.x<lo)))
            totals = moments(values,mask)
            cols = {key:val for key,(val,_) in totals.items()}
            cols.update({'n_'+key:n for key,(_,n) in totals.items()})
            frames.append(pl.DataFrame(dict(name=names,direction=signs[h],ic=b.ic[h],**cols))
                          .with_columns(date=pl.lit(b.date),code=pl.lit(b.code),h=pl.lit(h),
                                        delay=pl.lit(delay),size=pl.lit(size),side=pl.lit(side)))
    return pl.concat(frames).with_columns(pl.col(pl.Float64).fill_nan(None))


def summarize(df,by):
    keys = [k[2:] for k in df.columns if k.startswith('n_')]
    expr = [pl.col('ic').mean(),pl.col('direction').first()]
    for k in keys:
        n = pl.col('n_'+k).sum()
        expr.append(pl.when(n>0).then(pl.col(k).sum()/n).alias(k))
    count = 'n_taker' if 'taker' in keys else 'n_snap'
    expr.extend([pl.col(count).sum().cast(pl.Int64).alias('n'),
                 pl.col('date').filter(pl.col(count)>0).n_unique().alias('days'),
                 pl.col('code').filter(pl.col(count)>0).n_unique().alias('symbols')])
    out = df.group_by(by).agg(expr)
    if 'maker' in keys:
        out = out.with_columns(
            (pl.col('maker')-pl.col('maker_control')).alias('maker_gain'),
            (pl.col('taker')-pl.col('taker_control')).alias('taker_gain'),
            *[(pl.col(key)-(fee-FEE)*pl.col(key+'_fee_load')).alias(f'{key}_{fee}')
              for key in ['maker','taker'] for fee in (1.4,2.9,3.0)])
    return out.sort(by)


def run(mode):
    supp = json.loads((OUT/'supplement.json').read_text(encoding='utf8'))['factors']
    names = list(supp) if mode=='iopv' else [n for n in json.loads(
        (OUT/'manifest.json').read_text(encoding='utf8')) if n not in supp]
    codes = {'sh':['588000'],'sz':SZ,'iopv':['159845']}[mode]
    DevTestAuditLog(OUT/'dev_test_audit.jsonl').record_touch(
        caller='microbench.evaluate',identifier=mode,horizon_s=60,val_dates=TEST,
        n_candidates_evaluated=len(names)*len(HORIZONS)*(1 if mode=='sh' else len(PROFILES)),
        metadata=dict(horizons=HORIZONS,profiles=PROFILES if mode!='sh' else ['L2']))
    blocks = [block(date,c,names,mode) for date in DAYS for c in codes]
    scored = score(blocks,names,mode)
    scored.write_parquet(CACHE/f'{mode}_moments.parquet')
    group = ['name','h','delay','size']
    for phase,is_train in [('train',True),('test',False)]:
        sub = scored.filter(pl.col('date').is_in(TRAIN)==is_train)
        summary = summarize(sub,group)
        summary.write_csv(OUT/f'{mode}_{phase}.csv',float_precision=7)
        print(mode,phase,summary.height,flush=True)
    primary = scored.filter((pl.col('delay')==50)&(pl.col('size')==1000)&(pl.col('h')==60))
    summarize(primary,['name','date']).write_csv(OUT/f'{mode}_daily.csv',float_precision=7)
    summarize(primary.filter(~pl.col('date').is_in(TRAIN)),['name','side']).write_csv(
        OUT/f'{mode}_side.csv',float_precision=7)


if __name__=='__main__':
    for mode in ('iopv','sh','sz'):
        run(mode)
