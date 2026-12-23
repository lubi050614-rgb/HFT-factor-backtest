import pandas as pd,numpy as np,pyarrow.parquet as pq
from pathlib import Path
E=Path('/mnt/nas/bdeng/hft/experiments')
R=E.parent/'data/etf_pcf/releases'
F=E/'20261218_nav_index/out'
I=E/'20261218_implied_dc/out'
P=E/'20261219_arb_cells/out'
C='159915.SZ'
T=20260810
ix='399006.XSHE'
def get(d,k='INFO',f=C):
 return pd.read_parquet(R/str(d)/f'{d}_{k}.parquet',filters=[('fund_code','=',f)])
def read(fn,filters=None):
 return pd.read_parquet(F/(fn+'.parquet'),filters=filters or [('T','>=',20260803),('T','<=',20260814)])
def price(start,end=T,cs=None):
 filt=[('date','>=',start),('date','<=',end)]
 if cs is not None: filt.append(('code','in',cs))
 return pd.read_parquet(E/'20261215_pcf_cash/out/cache/prices_rq.parquet',filters=filt)

filt=[('T','>=',20260701),('T','<=',20260831)]
nav=read('final',filt+[('fund_code','=',C)]).set_index('T').sort_index()
div=read('dividend',filt+[('fund_code','=',C)]).set_index('T').sort_index()
days=nav.index.tolist()

import json
OUT=Path('/mnt/nas/dingzy/etf_workspace/outputs/sparse_jbl_1222_v1')
OUT.mkdir(parents=True,exist_ok=True)
cache=Path('.tmp_disk/sparse_data.pkl')
import os
refresh=os.getenv('REBUILD','1')=='1'
if refresh or not cache.exists():
    basket=pd.concat([get(d,'COMPONENT') for d in days])
    names=basket.drop_duplicates('security_code').set_index('security_code').security_name.to_dict()
    codes=sorted(basket[basket.trade_date==days[0]].security_code)
    assert len(codes)==100 and all(sorted(x.security_code)==codes for _,x in basket.groupby('trade_date'))
    px=price(days[0],days[-1],codes)
    prev=px.pivot(index='date',columns='code',values='prev_close').loc[days,codes].values
    close=px.pivot(index='date',columns='code',values='close').loc[days,codes].values
    intra=np.full_like(close,np.nan)
    base=np.full(len(days),np.nan)
    for i,day in enumerate(days):
        with np.load(P/'impm'/f'imp_{day}.npz') as z:
            mask=z['funds']==C
            if mask.any(): base[i]=z['m'][mask,236][0]
        with np.load(I/'px1m_lag'/f'day_{day}.npz') as z:
            j=pd.Index(z['codes']).get_indexer(codes)
            assert z['grid_ms'][236]==896*60000 and z['lags'][1]==3
            intra[i,j>=0]=z['px'][1,j[j>=0],236]
    pd.to_pickle((names,codes,prev,close,intra,base),cache)
names,codes,prev,close,intra,base=pd.read_pickle(cache)
print('missing',*[np.isnan(x).sum() for x in [close,prev,intra,base]],'base missing',nav.index[~np.isfinite(base)].tolist())
print('8/10',base[days.index(T)])
assert (nav.index==div.index).all() and nav.ok.all()
assert (nav.previous_trade_date.values[1:]==nav.index[:-1]).all()
assert np.allclose(nav.previous_nav_per_creation_redemption_unit.values[1:],nav.V_T.values[:-1])
y=(nav.nav_ret-nav.idx_ret-div.div_bk).values
dc=nav.dC_bp.values
assert np.max(np.abs(y-(dc-nav.idx_ret-div.div_bk+nav.bk_share*nav.bk_ret)))<1e-6
J='301308.SZ'

check=Path('.tmp_disk/pcfchecks.json')
if refresh or not check.exists():
    qa=[]
    for t,d in enumerate(days[1:],1):
        x=get(d).iloc[0]
        assert x.previous_trade_date==days[t-1] and abs(x.previous_nav_per_creation_redemption_unit-nav.V_T.iloc[t-1])<1e-5
        row=pd.read_parquet(P/f'rows/day_{d}.parquet',filters=[('fund_code','=',C)],columns=['imp_lag','dC']).iloc[0]
        assert abs(row.dC-dc[t])<1e-6
        qa.append([d,float(row.imp_lag)])
    check.write_text(json.dumps(qa))
assert all(lag==3 for d,lag in json.loads(check.read_text()) if d>=20260715)

def fit(X,Y,frac):
    # Standardized Lasso, squared error/(2n) + penalty*L1. Gauss-Southwell updates.
    n=len(Y)
    mu=X.mean(0)
    sd=X.std(0)
    sd[sd<1e-10]=1
    Z=(X-mu)/sd
    v=Y-Y.mean()
    score=Z.T@v/n
    penalty=frac*np.max(np.abs(score))
    b=np.zeros(len(score))
    grad=score.copy()
    gram=Z.T@Z/n
    for it in range(10000):
        z=b+grad
        move=np.sign(z)*np.maximum(np.abs(z)-penalty,0)-b
        j=np.argmax(abs(move))
        if abs(move[j])<1e-8: break
        b[j]+=move[j]
        grad-=gram[:,j]*move[j]
    else: raise AssertionError('Lasso convergence')
    assert np.max(abs(Z.T@(v-Z@b)/n))<=penalty+1e-7
    rank=np.argsort(-np.abs(b))
    lead=rank[0]
    k=score[lead]/sd[lead]
    assert np.max(abs(grad-(Z.T@(v-Z@b)/n)))<1e-7
    assert np.max(abs(grad[b!=0]-penalty*np.sign(b[b!=0])))<1e-7
    return b,sd,mu,lead,k,score/v.std()

def run(w=10,frac=.5,feature='yuan',extra=0):
    X=close-prev
    A=intra-prev
    if feature=='ret':
        X=X/prev*1e4
        A=A/prev*1e4
    if feature=='relative':
        X=X/prev*1e4-nav.idx_ret.values[:,None]
    records=[]
    seq=0
    prev_leader=None
    for t in range(w+extra,len(days)):
        end=t-extra
        h=slice(end-w,end)
        b,sd,mu,j,k,r=fit(X[h],y[h],frac)
        seq=(seq+1 if prev_leader==j else 1) if b[j]<0 else 0
        prev_leader=j
        beta=b/sd
        intercept=y[h].mean()
        post=intercept-k*mu[j]
        ji=codes.index(J)
        rec=dict(date=days[t],start=days[end-w],end=days[end-1],lead=codes[j],name=names[codes[j]],
            streak=seq,signal=seq>=3,active=int((abs(b)>1e-7).sum()),coef=beta[j],corr=r[j],
            refit=k,alpha=post,lead_std=b[j],jbl_coef=beta[ji],jbl_r=r[ji],
            slope_bp_per_1pct=k*prev[t,j]*.01 if feature=='yuan' else k*100,
            y=y[t],dC=dc[t],base1456=base[t],adj=intercept+(X[t]-mu)@beta,
            post=post+k*X[t,j],gate=post+k*X[t,j] if seq>=3 else 0.,
            adj1456=intercept+(A[t]-mu)@beta if feature!='relative' else None,
            gate1456=post+k*A[t,j] if seq>=3 and feature!='relative' else 0.,
            selected={codes[m]:beta[m] for m in np.argsort(-np.abs(b)) if abs(b[m])>1e-7})
        records.append(rec)
    return pd.DataFrame(records)
rr=run()

def loo(w=10):
    rows=[]
    for t in range(w,len(y)):
        h=slice(t-w,t)
        j=codes.index(rr.loc[rr.date==days[t],'lead'].iloc[0])
        v=y[h]-np.mean(y[h])
        x=(close-prev)[h,j]
        x=x-x.mean()
        res=v-x*(v@x)/(x@x)
        leverage=1/w+x*x/(x@x)
        pred_err=res/(1-leverage)
        rows.append([days[t],1-pred_err@pred_err/(y[h]@y[h]),(v**2).max()/(v@v),max(leverage),np.min([-np.corrcoef(np.delete(x,i),np.delete(v,i))[0,1] for i in range(w)])])
    return pd.DataFrame(rows,columns=['date','loo_r2','mass','lev','min_r'])
rr=rr.merge(loo(),on='date')

def scan():
    # Descriptive null for 3 consecutive highly negative correlations, searching all names and dates.
    n=days.index(T)-1  # all 18 pre-event fits, last observation 8/6
    rng=np.random.default_rng(159915)
    ym=np.stack([y[:n]]+[rng.permutation(y[:n]) for _ in range(5000)])
    peak=np.zeros(len(ym))
    hist=[]
    best=[]
    for t in range(10,n+1):
        sl=slice(t-10,t)
        xx=(close-prev)[sl]
        xx=xx-xx.mean(0)
        yy=ym[:,sl]-ym[:,sl].mean(axis=1,keepdims=True)
        r=-(yy/np.linalg.norm(yy,axis=1,keepdims=True))@(xx/np.maximum(1e-12,np.linalg.norm(xx,axis=0)))
        hist.append(r)
        if len(hist)>=3:
            low=np.minimum(np.minimum(*hist[-3:-1]),hist[-1])
            peak=np.maximum(peak,low.max(1))
            j=np.argmax(low[0])
            best.append((low[0,j],days[t],codes[j]))
            hist.pop(0)
    return dict(best=max(best),exceedances=int(sum(peak[1:]>=peak[0])),perms=5000,null99=np.quantile(peak[1:],.99))
def compare():
    z=read('final',filt)
    z=z[z.underlying_order_book_id==ix].merge(read('dividend',filt)[['fund_code','T','div_bk']],on=['fund_code','T'])
    z['res']=z.nav_ret-z.idx_ret-z.div_bk
    rows=[]
    for f,zz in z.groupby('fund_code'):
        v=zz.set_index('T').res.reindex(days)
        n=top=hits=0
        for t in range(10,days.index(T)):
            h=slice(t-10,t)
            if v.iloc[h].isna().any(): continue
            b,sd,mu,j,k,r=fit((close-prev)[h],v.iloc[h].values,.5)
            n+=1
            top+=int(codes[j]==J and b[j]<0)
            hits+=int(b[codes.index(J)]<-1e-7)
        rows.append(dict(fund=f,n=n,top=top,hits=hits))
    return rows

def scores(q):
    e=q.dC-q.base1456
    a=q.y
    return {col:float(np.mean(abs(s))) for col,s in dict(close=a,lasso=a-q.adj,gate=a-q.gate,
        raw1456=e,lasso1456=e-q.adj1456,gated1456=e-q.gate1456,
        guarded1456=e-q.gate1456*(q.mass<=.5)).items()}

sensitivity=[]
for feature in ('yuan','ret','relative'):
    for w in (5,8,10,15,20):
        q=run(w,feature=feature)
        sub=q[q.date<T]
        hit=sub[(sub.lead==J)&(sub.coef<0)]
        alarms=hit[hit.signal]
        sensitivity.append(dict(feature=feature,window=w,n=len(sub),leader=len(hit),included=int(sum(sub.jbl_coef<0)),
            first_hit=None if hit.empty else int(hit.date.min()),confirmed=None if alarms.empty else int(alarms.date.min()),
            other=int(sum(sub.signal & (sub.lead!=J)))))
diagnostics=[]
for frac,delay in [(.25,0),(.5,0),(.75,0),(.5,1)]:
    q=run(frac=frac,extra=delay)
    sub=q[q.date<T]
    hit=sub[(sub.lead==J)&(sub.coef<0)]
    alarms=hit[hit.signal]
    diagnostics.append(dict(frac=frac,extra_day=delay,n=len(sub),leader=len(hit),included=int(sum(sub.jbl_coef<0)),
        confirmed=None if alarms.empty else int(alarms.date.min())))
groups={'pre':rr[rr.date<T],'event':rr[rr.date==T],'after':rr[rr.date>T],'all':rr}
results={key:scores(frame) for key,frame in groups.items()}
# Test whether future labels can change a past fit or its intraday forecast.
orig=y
y=y.copy()
y[days.index(T):]+=100
probe=run().query('date<=20260810')
y=orig
for key in ['lead','jbl_coef','adj1456','gate1456']:
    assert probe[key].equals(rr.loc[rr.date<=T,key])
assert (rr.end<rr.date).all()
assert abs(rr[rr.date==T].base1456.iloc[0]-1.542574)<0.00001
controls=compare()
perm=scan()
print(results,diagnostics)
print('win count',sum(abs(groups['pre'].dC-groups['pre'].base1456-groups['pre'].gate1456)<abs(groups['pre'].dC-groups['pre'].base1456)))
print('event',rr[rr.date==T].to_dict('records'))
print('median',rr[rr.signal&(rr.date<T)].slope_bp_per_1pct.median())
report=dict(fund=C,dates=days,sensitivity=sensitivity,penalty=diagnostics,scores=results,
    daily=rr.to_dict('records'),peers=controls,shuffle=perm)
(OUT/'summary.json').write_text(json.dumps(report,default=float,allow_nan=False,ensure_ascii=False,indent=2))
lines=['# 159915 | 2026-07 to 2026-08 | Rolling sparse exposure',
    '', 'Train/search only. Each date uses PCF records for prior NAV. Target is NAV return less index return and basket dividend adjustment in bp. Candidates are all 100 PCF securities. No allocation or valuation marks enter the regressions.',
    '', 'A 10-day Lasso with standardized price changes and 0.5 times lambda-max ranks by absolute standardized coefficient. If the same negative leader persists for three days, refit one OLS slope with intercept for the 14:56 correction. Otherwise correction is zero. The final column is a post-hoc diagnostic that skips windows where one day exceeds half the centered target sum of squares.',
    '', '|Period|N|14:56 MAE (bp)|Lasso|Confirmed + refit|Post-hoc guard|','|---|---:|---:|---:|---:|---:|']
for key,m in results.items():
    lines.append(f"|{key}|{len(groups[key])}|{m['raw1456']:.4f}|{m['lasso1456']:.4f}|{m['gated1456']:.4f}|{m['guarded1456']:.4f}|")
lines.extend(['','|Available|Last NAV|Leader|Streak|Target (bp)|14:56 correction (bp)|','|---|---|---|---:|---:|---:|'])
for r in rr.itertuples():
    lines.append(f'|{r.date}|{r.end}|{r.name}|{r.streak}|{r.y:.4f}|{r.gate1456:.4f}|')
(OUT/'report.md').write_text('\n'.join(lines)+'\n')

