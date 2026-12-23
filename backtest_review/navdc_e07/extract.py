import pandas as pd, numpy as np, pyarrow.parquet as pq, json, os
from pathlib import Path
E=Path('/mnt/nas/bdeng/hft/experiments')
R=E.parent/'data/etf_pcf/releases'
F=E/'20261218_nav_index/out'
I=E/'20261218_implied_dc/out'
P=E/'20261219_arb_cells/out'
O=Path(os.environ['OUT'])

A=O.parent/'navdc_1222_s7p2'
Q=Path.cwd().parent/'navdc_1222_s7p2'
U=E/'20261217_arb_windows_v2/out/series'
K='fund_code'
base=pd.read_parquet(A/'baseline.parquet').query('20260803<=T<=20260828 and allowed and low')
base[['T',K,'valid','dc']].to_parquet('truth.parquet',index=False)
base=base[['T',K,'ix','idx_prev','V','E','fixed','D','delta','lag','b1456','allow_creation','allow_redemption','jbl']]
idx=pd.read_parquet(Q/'idx202608.parquet',columns=['datetime','order_book_id','close'])
idx['T']=idx.datetime.str[:10].str.replace('-','').astype(int)
idx=idx[idx['T'].isin(base['T'])].copy()
idx['time']=idx.datetime.str[11:16]
cl=idx.pivot(index=['T','order_book_id'],columns='time',values='close')
assert len(cl.columns)==240 and cl.columns[235]=='14:56'
def minute(st):
    # 09:30:00.100 / 13:00:00.100, last point .900. One 50ms dissemination step.
    return np.where(st<143997,(st+1)//1200,120+(st-143997+1)//1200)

def paths(a,d):
    r=(cl.loc[d].reindex(a.ix).values/a.idx_prev.values[:,None]-1)*1e4
    c=pd.read_parquet(Q/f'{d}_COMPONENT.parquet')
    c=c[(c.trade_date==d)&(c.security_code!='159900.SZ')&c.fund_code.isin(a.index)&(c.cash_substitution_flag==1)&(c.quantity>0)]
    z=np.load(Q/f'px{d}.npz')
    ix=pd.Index(z['codes']).get_indexer(c.security_code)
    fi=a.index.get_indexer(c.fund_code)
    b=np.zeros_like(r)
    px=z['px']
    for l in range(0,len(c),2000):
        sl=slice(l,l+2000)
        v=px[a.lag.values[fi[sl]]//3,ix[sl],1:241]
        v[ix[sl]<0]=np.nan
        np.add.at(b,fi[sl],c.quantity.values[sl,None]*v)
    m=r+a.D.values[:,None]+((a.V-a.E-a.fixed).values[:,None]-b)*1e4/a.V.values[:,None]
    assert np.allclose(m[:,235],a.b1456,atol=1e-6,equal_nan=True)
    old=np.load(Q/f'imp{d}.npz')
    pos=pd.Index(old['funds']).get_indexer(a.index)
    mid=old['m'][pos,1:].astype(float)
    mid[(pos<0)|(a.ix!=a['index'])|(a.lag!=a.imp_lag)|(abs(a.V-a.v0)>.001)]=np.nan
    mid+=(a.D-a.div_bp).values[:,None]
    return m,mid,r

def add(e,a,st):
    i=a.index.get_indexer(e.fund_code)
    j=minute(st)
    e['k']=j
    e['B0']=m[i,j-1]
    e['mid']=mid[i,j-1]
    e['corr']=r[i,j-1]*a.delta.fillna(0).values[i]
    e['jbl']=a.jbl.values[i]
    e['eligible']=np.where(e.dir==0,a.allow_creation.values[i],a.allow_redemption.values[i])==1
    assert (i>=0).all()
    return e

coverage=[]
for d,g in base.groupby('T'):
    meta=json.loads((P/f'timing/{d}.json').read_text())
    assert (meta['step_ms'],meta['feed_steps'])==(50,1)
    rows=pd.read_parquet(P/f'rows/day_{d}.parquet',columns=[K,'usable','pure','has_dC','index','imp_lag','V','div_bp','n_grid']).rename(columns={'V':'v0'})
    a=g.set_index(K).join(rows.set_index(K),validate='1:1')
    a['clean']=(meta['n_err']==0 and meta['audit_match']>=.99)
    if not a.clean.all():
        coverage.append(a.reset_index())
        continue
    m,mid,r=paths(a,d)
    def read_ep():
        e=pd.read_parquet(P/f'eps/ep_{d}.parquet',columns=[K,'dir','st','n','xnet0','peak','imp'],filters=[('sig','=',0)])
        return e[e.fund_code.isin(a.index)].copy()
    e=read_ep()
    e['T']=d
    assert (e.xnet0>0).all() and (e.peak+1e-5>=e.xnet0).all()
    add(e,a,e.st.values)
    e['end_k']=minute((e.st+e.n-1).values)
    e['same']=e.end_k==e.k
    # Peak time unknown. Use path extrema solely for ex-post bounds across minutes.
    for key in ['lo0','hi0','lo1','hi1']:
        e[key]=np.nan
    for row in e[~e.same & ~e.k.isin([0,120])].itertuples():
        i=a.index.get_loc(row.fund_code)
        js=slice(row.k-1,row.end_k)
        v=(2*row.dir-1)*m[i,js]
        h=v+(2*row.dir-1)*r[i,js]*a.delta.fillna(0).iloc[i]
        e.loc[row.Index,['lo0','hi0','lo1','hi1']]=[v.min(),v.max(),h.min(),h.max()]
    e['boundary']=np.where(e.st<143997,(e.st+2)%1200,(e.st-143997+2)%1200)==0
    e['mid_diff']=e.mid-e.imp-(a.D-a.div_bp).reindex(e.fund_code).values
    check=e[~e.boundary & (e.k>0)].mid_diff.dropna()
    assert check.abs().max()<.001 or check.empty
    e.to_parquet(f'e{d}.parquet',index=False)
    full=[]
    for f in sorted(U.glob(f'*_{d}.parquet')):
        code=f.name.split('_')[0]
        if code not in a.index:continue
        frame=pd.read_parquet(f,columns=['ts','net_p_live','net_d_live'])
        t=(frame.ts.values//1000000+8*3600000)%86400000
        assert np.array_equal(t,np.r_[np.arange(34200100,41400000,100),np.arange(46800100,53820000,100)])
        # Map each raw 100ms observation to the decision 50ms later. Omit session endpoints outside v6.
        st=np.where(t<41400000,(t-34200100)//50,143997+(t-46800100)//50)+1
        for side,col in enumerate(['net_p_live','net_d_live']):
            x=frame[col].values
            sel=(x>0)&(t!=41399900)&(t!=53819900)
            u=pd.DataFrame({K:code,'T':d,'dir':side,'st':st[sel],'xnet0':x[sel]})
            add(u,a,u.st.values)
            full.append(u)
    f=pd.concat(full,ignore_index=True)
    f.to_parquet(f'f{d}.parquet',index=False)
    common=e.merge(f,on=[K,'dir','st'],suffixes=('','_100'))
    diff=(common.xnet0-common.xnet0_100).abs()
    a['archive']=a.usable.eq(True)&a.pure.eq(True)&a.has_dC.eq(True)
    a['has_path']=np.isfinite(m[:,235])
    a['has_mid']=np.isfinite(mid[:,235])
    a['series']=[(U/f'{k}_{d}.parquet').exists() for k in a.index]
    coverage.append(a.reset_index())
    print(d,len(a),len(e),len(f),len(diff),diff.max(),len(check))
pd.concat(coverage).to_parquet('coverage.parquet',index=False)
