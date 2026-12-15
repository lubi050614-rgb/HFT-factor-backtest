"""Evaluate locked rules, retaining day x instrument sufficient statistics."""
import json
import numpy as np
import polars as pl
from numba import njit
from microbench.evaluate import net,matched
from microbench.protocol import DAYS,PROFILES,FEE
from hft_autofactor.explore.dev_audit import DevTestAuditLog
from .build import (ROOT,RESULT,SZ,NEW,AUX,BASE,IO,NAMES,SPARSE,PRIMARY,CONC,check,digest,dump)
from .freeze import act,cuts,transform,baskets

@njit(cache=True)
def cooldown(t,a,h):
    b=np.zeros_like(a)
    for j in range(a.shape[1]):
        available=0
        for k in range(len(t)):
            if a[k,j]!=0 and t[k]>=available:
                b[k,j]=a[k,j]
                available=t[k]+(h+1)*1000
    return b

class Rules:
    def __init__(self,model,extended,code=None):
        self.extended=extended
        self.keep=model['keep']
        self.n=len(NAMES if extended else BASE)
        self.sign=model['sign'][:self.n]
        x=model['x']
        self.ref=x[:,:self.n] if code is None else model[code]
        self.single_q=cuts(self.ref)
        self.q=cuts(x[:,[*range(len(BASE)),-1]]) if code is None else model['q'+code]
        if extended:
            # Historical supplement exists on one ticker. Use identical rows to calibrate all arms.
            from .freeze import train
            fit=train('159845')[:,:self.n]
        else:
            fit=self.ref
        self.keys,values=baskets(transform(fit,self.ref,self.sign),self.keep,extended,True)
        self.limits=cuts(values)

    def decisions(self,frame):
        x=frame.select(BASE+[SPARSE]).to_numpy()
        singles=act(x,self.q)
        chosen={name:singles[:,(BASE+[SPARSE]).index(name)]*sign for name,h,sign in PRIMARY}
        raw=frame.select(NAMES[:self.n]).to_numpy()
        z=transform(raw,self.ref,self.sign)
        single=act(raw,self.single_q)*self.sign
        names,v=baskets(z,self.keep,self.extended,True)
        assert names==self.keys
        combos=act(v,self.limits)
        # Paired ablation, exact same conc timestamps, break a tie in favour of original side.
        for name in ['core','extended'] if self.extended else ['core']:
            vote=np.sign(v[:,names.index(name)])
            anchor=chosen[CONC]
            chosen['side_'+name]=np.where((anchor!=0)&(vote!=0),vote,anchor)
            chosen['confirm_'+name]=np.where(vote==anchor,anchor,0.)
        return (list(chosen)+names+['single/'+n for n in NAMES[:self.n]],
                np.column_stack([*chosen.values(),combos,single]))

def measure(t,spread,g,h,side,size):
    vol=g['filled']
    fill=(vol>0).astype(float)
    exit_px=g['mk_exit'+str(h)]
    y=np.where(fill,net(g['limit_px'],exit_px,side)*vol/size,0.)
    tk=net(g['entry_px'],g['tk_exit'+str(h)],side)*g['entry_qty']/size
    bucket=t//1800000*10+np.clip(np.rint(spread*1000),1,3).astype(int)
    ok=np.isfinite(y)
    load=np.where(fill,(1+exit_px/g['limit_px'])*vol/size,0.)
    # No deletion of unmatched requests. Missing marks and exits are counted explicitly.
    return dict(n=np.ones(len(t)),priced=ok.astype(float),fills=fill,qty=vol/size,
                reject=(g['queue']<0).astype(float),ev=y,fee_load=load,
                reference=matched(y,bucket),ref_fill=matched(fill,bucket),
                move5=g['move5'],move_n=np.isfinite(g['move5']).astype(float),
                taker=tk,tk_n=np.isfinite(tk).astype(float))

def block(root,date,code,rules,cohort):
    folder=root/'blocks'/(date+'_'+code)
    df=pl.read_parquet(folder/'x.parquet')
    t,spread=df['ts_ms'].to_numpy(),df['spread'].to_numpy()
    groups=pl.read_parquet(folder/'y.parquet').partition_by(['delay_ms','size','side'],as_dict=True)
    names,dec=rules.decisions(df)
    tables=[]
    for h in [60,900]:
        for delay,size in PROFILES:
            use=[i for i,n in enumerate(names) if (h==900)==(i<2)
                 and ('/' not in n or (delay,size)==PROFILES[0])]
            ok=t+1000*h+500<np.where(t<46800000,41400000,53820000)
            base=dec[ok][:,use]
            labels=[]
            for side in (1,-1):
                g=groups[delay,size,side]
                if not np.array_equal(g['ts_ms'].to_numpy(),t): raise ValueError('probe mismatch')
                values=measure(t[ok],spread[ok],{k:g[k].to_numpy()[ok] for k in g.columns},h,side,size)
                labels.append(np.nan_to_num(np.column_stack(list(values.values())),nan=0.))
            for cool in ([False,True] if (delay,size)==PROFILES[0] else [False]):
                a=cooldown(t[ok],base,h) if cool else base
                mat=(a>0).T.astype(float)@labels[0]+(a<0).T.astype(float)@labels[1]
                tables.append(pl.DataFrame(dict(name=[names[i] for i in use],cohort=cohort,
                    date=date,code=code,h=h,delay=delay,size=size,cool=cool,
                    eligible=int(ok.sum()),buys=(a>0).sum(0),
                    **dict(zip(values,mat.T)))))
    return pl.concat(tables)

def evaluate(root=ROOT,dates=DAYS,out=RESULT,forward=False):
    for d in dates: check(d,forward)
    out.mkdir(exist_ok=True,parents=True)
    frozen=json.loads((RESULT/'frozen.json').read_text(encoding='utf8'))
    if digest(ROOT/'freeze.npz')!=frozen['reference'] or digest(RESULT/'groups.csv')!=frozen['membership']:
        raise ValueError('changed calibration')
    model=np.load(ROOT/'freeze.npz')
    tables=[]
    for cohort,codes in ([('forward',SZ)] if forward else [('new',NEW),('aux',AUX)]):
        for h in [60,900]:
            DevTestAuditLog(out/'audit.jsonl').record_touch(
                caller='validation.evaluate',identifier=cohort,horizon_s=h,val_dates=dates,
                n_candidates_evaluated=2 if h==900 else (167 if cohort=='aux' else 155),
                metadata=dict(symbols=codes,profiles=PROFILES,reference=frozen['reference']))
        shared=None if forward else Rules(model,cohort=='aux')
        for c in codes:
            policy=shared or Rules(model,False,c)
            for d in dates:
                tables.append(block(root,d,c,policy,cohort))
            print(cohort,c,flush=True)
    df=pl.concat(tables)
    df.write_parquet(out/'blocks.parquet')
    dump(out/'inputs.json',{d:json.loads((root/'inputs'/(d+'.json')).read_text()) for d in dates})
    return df

if __name__=='__main__': evaluate()
