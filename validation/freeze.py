"""Fit factor transforms, redundancy groups and portfolio rules on original training panels only."""
import numpy as np
import polars as pl
from microbench.factors import features
from microbench.execution import probes
from .build import (ROOT,RESULT,CACHE,OUT,TRAIN,SZ,NAMES,BASE,IO,PRIMARY,SPARSE,CONC,
                    watch,guard,dump,digest,NEW,AUX)

def train(code):
    rows=[]
    for date in TRAIN:
        guard(date)
        df=features(date,code)
        ids=probes(df)
        cols=[]
        for part,names in [('scores',BASE+[SPARSE]),('supplement',IO)]:
            if part=='supplement' and code!='159845':
                cols.append(np.full((len(ids),len(IO)),np.nan))
                continue
            x=pl.read_parquet(CACHE/part/f'{date}_{code}.parquet',columns=['ts_ms',*names])
            assert df['ts_ms'].equals(x['ts_ms'])
            cols.append(x.select(names).to_numpy()[ids])
        rows.append(np.column_stack(cols))
    return np.vstack(rows)[:,[*(range(len(BASE))),*range(len(BASE)+1,len(NAMES)+1),len(BASE)]]

def orientation():
    signs={}
    for group in ['sz','iopv']:
        rows=pl.read_csv(OUT/(group+'_train.csv')).filter(
            (pl.col('h')==60)&(pl.col('size')==1000)&(pl.col('delay')==50))
        signs.update(dict(rows.select('name','direction').iter_rows()))
    return np.array([signs[n] for n in NAMES+[SPARSE]])

def cuts(x):
    return np.nanquantile(x,[.05,.95],axis=0)

def act(x,q):
    return ((x>q[1]).astype(float)-(x<q[0]))*np.isfinite(x)

def transform(x,reference,sign):
    z=np.full_like(x,np.nan,dtype=float)
    for j in range(x.shape[1]):
        r=reference[:,j]
        r=np.sort(r[np.isfinite(r)])
        if not len(r): continue
        v=x[:,j]
        ok=np.isfinite(v)
        z[ok,j]=((r.searchsorted(v[ok])+r.searchsorted(v[ok],'right'))/len(r)-1)*sign[j]
    return z

def similarities(x,sign):
    z=transform(x,x,sign)
    m=np.isfinite(z).astype(float)
    n=m.T@m
    z=np.nan_to_num(z)
    s=z.T@m
    var=(z*z).T@m-s*s/np.maximum(n,1)
    var=np.maximum(var,0)
    rho=(z.T@z-s*s.T/np.maximum(n,1))/np.maximum(1e-10,np.sqrt(var*var.T))
    a=act(x,cuts(x))*sign
    hits=(a*a).T@m
    overlap=(a.T@a)/np.maximum(1,np.sqrt(hits*hits.T))
    return rho,overlap,n,np.minimum(hits,hits.T)

def groups(main,aux,limit=.8,tail=.75):
    q=dict(watch.select('name','quality').iter_rows())
    chosen=[]
    rows=[]
    for pool,mat in [(BASE,main),(IO,aux)]:
        r,o,n,t=mat
        for name in sorted(pool,key=lambda k:(-q[k],k)):
            i=NAMES.index(name)
            similar=[j for j in chosen if n[i,j]>=500 and
                     (abs(r[i,j])>=limit or (t[i,j]>=30 and abs(o[i,j])>=tail))]
            if similar:
                j=max(similar,key=lambda j:max(abs(r[i,j])/limit,abs(o[i,j])/tail if t[i,j]>=30 else 0))
            else:
                j=i
                chosen.append(i)
            rows.append(dict(name=name,representative=NAMES[j],keep=i==j,train_quality=q[name],
                        panel='159845' if pool is IO else 'five',rank_corr=r[i,j],
                        tail_cosine=o[i,j],common=int(n[i,j]),min_tail=int(t[i,j])))
    return pl.DataFrame(rows)

def baskets(z,keep,extended,loo):
    """Use sums for threshold portfolios. A missing input contributes a neutral vote."""
    z=np.nan_to_num(z)
    n=len(NAMES if extended else BASE)
    idx=[i for i in range(n) if keep[i]]
    base=[i for i in idx if i<len(BASE)]
    core=z[:,base].sum(1)
    full=z[:,idx].sum(1)
    data={'raw155':z[:,:len(BASE)].sum(1),'core':core}
    if extended: data.update(raw167=z[:,:n].sum(1),extended=full)
    if loo:
        for i,name in enumerate(NAMES[:n]):
            data['variant/'+name]=full+(-1 if keep[i] else 1)*z[:,i]
    return list(data),np.column_stack(list(data.values()))

def fit():
    RESULT.mkdir(exist_ok=True,parents=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    xs={s:train(s) for s in SZ}
    x=np.vstack(list(xs.values()))
    sign=orientation()
    assert np.all(abs(sign)==1)
    a=similarities(x[:,:len(BASE)],sign[:len(BASE)])
    b=similarities(xs['159845'][:,:-1],sign[:-1])
    g=groups(a,b)
    g.write_csv(RESULT/'groups.csv',float_precision=8)
    keep=np.array([v in set(g.filter(pl.col('keep'))['name']) for v in NAMES])
    counts={str((r,t)):groups(a,b,r,t)['keep'].sum() for r,t in [(.7,.65),(.8,.75),(.9,.85)]}
    path=ROOT/'freeze.npz'
    np.savez_compressed(path,x=x,sign=sign,keep=keep,**{s:v[:,:len(BASE)] for s,v in xs.items()},
                        **{'q'+s:cuts(v[:,[*range(len(BASE)),-1]]) for s,v in xs.items()})
    config=dict(names=NAMES,primary=PRIMARY,train=TRAIN,universe=NEW,iopv=AUX,threshold_counts=counts,
                old_list=digest(OUT/'maker_attribution.csv'),membership=digest(RESULT/'groups.csv'),
                source=digest(__import__('pathlib').Path(__file__)),reference=digest(path),
                direction=sign.tolist(),primary_cuts={name:cuts(x[:,(NAMES+[SPARSE]).index(name)]).tolist()
                                                       for name,h,d in PRIMARY})
    dump(RESULT/'frozen.json',config)
    print(config['primary_cuts'],counts,g.filter(pl.col('keep')).group_by('panel').len())

if __name__=='__main__': fit()
