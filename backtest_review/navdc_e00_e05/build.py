"""Rebuild daily baskets, minute paths and July lags from the PCF and forward-asof caches."""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from numba import njit
import study

O=Path(os.environ['OUT'])
R=Path('/mnt/nas/bdeng/hft/data/etf_pcf/releases')
H='previous_nav_per_creation_redemption_unit'
U='creation_redemption_unit'
K='fund_code'
# E01, isolated legacy replay. Inputs restricted by study to July through August 28.
df=study.data()
tot=df.loc[(df['T']<=20260730)&(df['T']!=20260727)].groupby(K).size()
old,keys=study.study(df[df.fund_code.isin(tot[tot>=15].index)])
print(old['rows'],old['scores']['fixed']['mae'],old['scores']['huber_beta_only']['mae'])
assert abs(old['scores']['fixed']['mae']-2.3864)<.00005
assert abs(old['scores']['huber_beta_only']['mae']-1.8722)<.00005
oldrows=df.merge(keys,on=[K,'T'])
gap=oldrows[abs(oldrows.err-oldrows.z)>.1].merge(pd.read_parquet('final.parquet')[[K,'T','res_act','res_est_ref_rq',H,'res_act_fixedclose']],on=[K,'T'])
gap['gap']=gap.err-gap.z
assert len(gap)==5 and np.allclose(gap.gap,(gap.res_est_ref_rq-gap.res_act)*1e4/gap[H])
gap.to_parquet(O/'five_exceptions.parquet')
oldrows.to_parquet('legacy.parquet')
print('E01',old['scores']['fixed']['mae'],old['scores']['huber_beta_only']['mae'])
# Aggregate by fund in row-major order. Missing positive quantities are not silently dropped.
@njit(cache=True)
def baskets(px,fi,si,qty,n):
    b=np.zeros((n,px.shape[1]))
    for k in range(len(fi)):
        for j in range(px.shape[1]):
            b[fi[k],j]+=qty[k]*px[si[k],j]
    return b

panel=pd.read_parquet('panel.parquet',columns=[K,'T','underlying_name','symbol','underlying_order_book_id','idx_prev','idx_ret'])
days=sorted(panel['T'].unique().tolist())+[20260831]
univ=pd.read_parquet('prices.parquet')
codes=pd.Index(sorted(univ.code.unique()))
points=[1,30,90,180,236]
times=['0931','1000','1100','1400','1456']
def info(t):
    df=pd.read_parquet(f'{t}_INFO.parquet')
    x=df[df.trade_date==t].set_index(K)
    assert x.index.is_unique
    for col in x.columns:
        if col=='underlying_code': x[col]=x[col].astype('string')
        else: x[col]=pd.to_numeric(x[col],errors='coerce')
    return x
def minutes(month):
    b=pd.read_parquet(f'idx{month}.parquet',columns=['datetime','order_book_id','close'])
    b['T']=b.datetime.str[:10].str.replace('-','').astype(int)
    b['hm']=b.datetime.str[11:16]
    return b.pivot(index=['T','order_book_id'],columns='hm',values='close')
ms=minutes(202607)
allrows=[]; rough=[]; selected={}; legacy=[]
Y=np.full((len(days)-1,len(codes)),np.nan)
prev=Y.copy(); price=Y.copy(); intr=np.full((len(days)-1,len(codes),5,5),np.nan,dtype='f4')
baskets_list={}
for t,d in enumerate(days[:-1]):
    if d==20260803:
        r=pd.concat(rough).groupby('ix').mean().dropna(how='all')
        selected={k:int(v) for k,v in r.idxmin(axis=1).dropna().items()}
        r.to_csv(O/'lag_july.csv')
        ms=minutes(202608)
        print('lag',pd.Series(selected).value_counts().to_dict())
    a=info(d).join(panel[panel['T']==d].set_index(K).drop(columns='T'))
    a=a.rename(columns={'underlying_order_book_id':'ix'})
    a['T']=d
    a['mgr_src']='SZ_raw'
    a['V']=a[H]
    a['E']=a.estimated_cash_component
    a['t']=t
    a['mgr']=pd.read_parquet(R/str(d)/f'{d}_SZ_INFO_RAW.parquet',columns=['SecurityID','FundManagementCompany']).set_index('SecurityID').FundManagementCompany.reindex(a.index)
    c=pd.read_parquet(f'{d}_COMPONENT.parquet')
    c=c[(c.trade_date==d)&(c.security_code!='159900.SZ')&c.fund_code.isin(a.index)].copy()
    p=univ[univ.date==d].set_index('code').reindex(codes)
    close=p.close.to_numpy()
    pre=p.prev_close.to_numpy()
    prev[t]=pre
    price[t]=close
    dr=(1-p.prev_close/p.prevday_close).to_numpy()
    cash=np.where((dr>1e-5)&(dr<.09),dr,0.)
    zi=np.load(f'px{d}.npz')
    raw=np.load(f'raw{d}.npz')
    assert np.array_equal(zi['codes'],raw['codes'])
    loc=pd.Index(zi['codes']).get_indexer(codes)
    active=(loc>=0)&(raw['nrow'][loc]>0)&(pre>0)&(close>0)
    Y[t]=np.where(active & ~(abs(dr)>=.09),close-pre,np.nan)
    # Current membership, including zero-quantity constituents, only.
    n=len(a)
    names=a.index.to_numpy()
    ci=codes.get_indexer(c.security_code)
    fi=a.index.get_indexer(c.fund_code)
    mkt=c.underlying_security_market.isin(['101','102','106']).to_numpy()
    f=c.cash_substitution_flag.to_numpy()
    q=c.quantity.fillna(0.).to_numpy()
    variable=(f==1)&(q>0)
    fix=c.substitution_cash_amount.fillna(0).to_numpy()+c.creation_substitution_cash_amount.fillna(0).to_numpy()
    fallback=(f==2)&(q>0)&c.substitution_cash_amount.isna().to_numpy()&c.creation_substitution_cash_amount.isna().to_numpy()
    def agg(x):
        return np.bincount(fi,weights=x,minlength=n)
    a['other']=agg(~mkt | ~np.isin(f,[1,2]))>0
    a['fixed']=agg(np.where(f==2,np.where(fallback,q*pre[ci],fix),0.))
    a['miss']=agg((variable|fallback)&((ci<0)|~(pre[ci]>0)))>0
    a['cnt']=agg(variable)
    a['ref']=agg(np.where(variable,q*pre[ci],0))
    a['e_gap']=1e4*(a.V-a.fixed-a.ref-a.E)/a.V
    a['D']=agg(np.where(variable,q*pre[ci]*cash[ci],0))/a.ref*1e4
    a['corp']=agg(variable&(abs(dr[ci])>1e-5))
    a['bonus']=agg(variable&(abs(dr[ci])>=.09))
    a['jbl']=agg(c.security_code.to_numpy()=='301308.SZ')>0
    a['code_mismatch']=a.underlying_code.notna()&(a.underlying_code.str.upper()!=a.ix.str.split('.').str[0].str.upper())
    a['switch']=(a[U]!=info(days[t-1])[U].reindex(a.index)) if t else False
    a['reason']=np.select([
        a.other|~(a.cnt>0),~(a.V>0)|~(a[U]>0)|a.E.isna()|a.miss|a.fixed.isna(),
        a.ix.isna()|~(a.idx_prev>0)|a.underlying_name.fillna('').str.contains('全收益|净收益|债券')|a.code_mismatch,
        a.switch,(a.dividend_per_creation_redemption_unit.fillna(0)!=0)|(a.e_gap.abs()>.1),
        (a.allow_creation!=1)&(a.allow_redemption!=1)],
        ['asset','inputs','index','unit','dividend_or_ref','closed'],default='ok')
    # Labels are only joined after the decision fields and are not used for fitting lag.
    a['allowed']=a.reason.eq('ok')
    ok=a.allowed.to_numpy()
    use=(ci>=0)&mkt&ok[fi]
    for k,g in pd.DataFrame({'fi':fi[use],'i':ci[use]}).groupby('fi'):
        baskets_list[t,names[k]]=np.unique(g.i.values).astype('i4')
    a['basket_close']=agg(np.where(variable,q*close[ci],0.))
    a['lag']=a.ix.map(selected).fillna(0).astype(int)
    a['lag_missing']=~a.ix.isin(selected)
    assert np.array_equal(zi['lags'],[0,3,6,9,12])
    hh=[f'{v//3600000:02d}:{v//60000%60:02d}' for v in zi['grid_ms'][1:241]]
    assert [hh[k-1].replace(':','') for k in points]==times
    ixpath=ms.loc[d].reindex(index=a.ix,columns=hh).to_numpy()
    ixret=(ixpath/a.idx_prev.where(a.idx_prev>0).to_numpy()[:,None]-1)*1e4
    rr=pd.DataFrame({'ix':a.ix.to_numpy()})
    pr=zi['px']
    keep=ok[fi]&variable&(ci>=0)
    kfi=fi[keep];ksi=ci[keep];kq=q[keep]
    adj=(a.V-a.E-a.fixed).to_numpy()
    V=a.V.to_numpy()
    dd=a.D.to_numpy()
    paths=np.full((5,n,5),np.nan)
    jp=np.array(points)-1
    for l,L in enumerate(zi['lags']):
        px=pr[l,loc,:]
        px[loc<0]=np.nan
        intr[t,:,l,:]=px[:,points]
        js=slice(1,240) if d<20260801 else points
        z=ixret[:,:239] if d<20260801 else ixret[:,jp]
        b=baskets(np.ascontiguousarray(px[:,js]),kfi,ksi,kq,n)
        implied=(adj[:,None]-b)*1e4/V[:,None]+z+dd[:,None]
        implied[~ok]=np.nan
        if d<20260801:
            rr[int(L)]=np.mean(np.diff(implied[:,1:239],axis=1)**2,axis=1)
            implied=implied[:,jp]
        paths[l]=implied
    if d<20260801:rough.append(rr)
    for j,h in enumerate(times):
        a['idx'+h]=ixret[:,jp[j]]
        a['b'+h]=paths[a.lag.to_numpy()//3,np.arange(n),j]
    a['zero']=paths[0,:,-1]
    with np.load(f'imp{d}.npz') as imp:
        a['old']=pd.Series(imp['m'][:,236],index=imp['funds']).reindex(a.index)
    nxt=info(days[t+1])
    nxt=nxt[nxt.previous_trade_date==d].reindex(a.index)
    a['stamp']=days[t+1]
    a['C']=nxt.previous_cash_component
    a['newV']=nxt[H]
    a['changed']=nxt[U]!=a[U]
    a['dc']=(a.C-a.E)/a.V*1e4
    a['nav']=(a.newV/a.V-1)*1e4
    a['z']=a.nav-a.idx_ret-a.D
    a['bclose']=a.idx_ret+a.D+(a.V-a.E-a.fixed-a.basket_close)/a.V*1e4
    a['residual']=a.dc-a.bclose-a.z
    a['valid']=~a.changed&a.dc.notna()&a.newV.gt(0)
    allrows.append(a.reset_index())
    if t%10==0:print(d,int(ok.sum()),int(a.b1456.notna().sum()))

a=pd.concat(allrows,ignore_index=True)
a['decision_proxy']='bar_end+50ms'
a['pcf_proxy']='trade_date_open'
a.to_parquet('audit.parquet')
a.drop(columns=['newV','C','dc','valid','nav','changed','z','idx_ret','basket_close','bclose','residual','old']).to_parquet(O/'pcf_audit.parquet')
a[[K,'T','C','newV','dc','valid','nav','changed','z','idx_ret','basket_close','bclose','residual','stamp']].to_parquet(O/'labels.parquet')
pd.to_pickle(baskets_list,'members.pkl')
np.savez('matrix.npz',Y=Y,prev=prev,prices=price,intr=intr,codes=codes.to_numpy(dtype=str))
j=a[a.fund_code.eq('159915.SZ')&(a['T']>=20260715)]
jcheck=(j.old-j.dc).abs().sum()
print('jbl',len(j),jcheck, 'last day from existing local report only')
print(a.reason.value_counts(),a.loc[a.allowed & a.valid,'residual'].abs().describe())
res=dict(legacy=old,jbl33_sum=jcheck,lag=pd.Series(selected).value_counts().to_dict(),gaps=gap[[K,'T','res_act','gap']].to_dict('records'))
(O/'legacy_parity.json').write_text(json.dumps(res,default=float))
print('OK')
