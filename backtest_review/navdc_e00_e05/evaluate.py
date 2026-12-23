from models import *
import models as m
m.prepare()
a=pd.read_parquet('all.parquet')
assert (a.fund_code==m.df.fund_code).all()
low=a.paired&a.low
models=['B0','B1','July','half','S0','S1','S2','S3','C1','C2']
def summary(q,col='S2',base='B1'):
    err=q.dc-q[col]
    e0=q.dc-q[base]
    use=err.notna()&e0.notna()
    e=err[use]
    b=e0[use]
    if not len(e):return {}
    dates=q.loc[use,'T']
    day=abs(e).groupby(dates).mean()
    daily=abs(b).groupby(dates).mean()-day
    return dict(n=len(e),funds=q.loc[use,K].nunique(),days=len(day),mae=day.mean(),base=day.mean()+daily.mean(),
        gain=daily.mean(),pooled=abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),
        p95=abs(e).quantile(.95),p99=abs(e).quantile(.99),worst=day.max(),wins=int((daily>0).sum()),
        changed=int((e!=b).sum()),better=int((abs(e)<abs(b)).sum()),worse=int((abs(e)>abs(b)).sum()))
def ci(vals):
    rng=np.random.default_rng(1222)
    n=len(vals);ans={}
    for l in (1,3,5):
        start=rng.integers(0,n-l+1,size=(5000,(n+l-1)//l))
        ii=(start[:,:,None]+np.arange(l)).reshape(5000,-1)[:,:n]
        ans[l]=np.quantile(np.asarray(vals)[ii].mean(axis=1),[.025,.975]).tolist()
    return ans

q=a[low].copy()
q['gain']=abs(q.dc-q.B1)-abs(q.dc-q.S2)
q['beta_gain']=abs(q.dc-q.B0)-abs(q.dc-q.B1)
byday=q.groupby('T')[['beta_gain','gain']].mean()
byday['size']=q.groupby('T').size()
byday['active']=q.groupby('T').guard.sum().astype(int)
byday.to_csv(O/'daily.csv')
ex=byday.nlargest(2,'gain').index
shock=(a.valid & a.allowed & (a.u.abs()>=10)).astype(int)
a['shock_age']=a.t-a.t.where(shock==1).groupby(a[K]).ffill().groupby(a[K]).shift()
q['shock_age']=a.loc[low,'shock_age']
q['shock']=pd.cut(q.shock_age,[0,1,5,10],labels=['1','2-5','6-10'])
q.to_parquet(O/'stress.parquet')
r=dict(
    counts=dict(audit=len(a),aug=int(sum(a['T']>=20260803)),reason=a.loc[a['T']>=20260803].reason.value_counts().to_dict(),
                low_before=int((a.allowed & a.low & (a['T']>=20260803)).sum()),
                no_index=int((a.allowed&a.low&(a['T']>=20260803)&a.idx1456.isna()).sum()),
                no_basket=int((a.allowed&a.low&(a['T']>=20260803)&a.idx1456.notna()&a.B0.isna()).sum()),
                pending=int((a.allowed&a.low&(a['T']>=20260803)&a.B0.notna()&~a.valid).sum()),
                beta_missing=int(q.delta.isna().sum()),sparse_missing=int(q.nnz.isna().sum()),s3_failed=int(q.huber_fail.sum()),
                no_lag=int(q.lag_missing.sum()),resid_high=int(sum(q.residual.abs()>.1)),calendar=byday.reset_index().to_dict('records')),
    primary={k:summary(q,k,'B0' if k=='B1' else 'B1') for k in models},
    broad={k:summary(a[a.paired],k) for k in models},
    ci={k:ci(byday[k]) for k in ['beta_gain','gain']},
    stress={key:summary(q[mask]) for key,mask in dict(noJBL=~q.jbl,no915=q.fund_code!='159915.SZ',
            no810=q['T']!=20260810,no2=~q['T'].isin(ex),only_active=q.guard==True,
            no_gap=q.residual.abs()<=.1,no563300=q.fund_code!='563300.SH',
            no_worst=q.index!=q.gain.idxmin(),onSH=q.fund_code.str.endswith('.SH'),onSZ=q.fund_code.str.endswith('.SZ'),
            large=q.cnt>=100,small=q.cnt<100,fullfit=q.delta.notna()&q.nnz.notna()).items()},
    shock={str(k):{v:summary(g,v) for v in ['S1','S2','S3']} for k,g in q.groupby('shock',observed=True)},
    timing={},sensitivity={})
for h in grid:
    hq=a[(a['T']>=20260803)&a.allowed&a.low&a.valid].copy()
    hq['x']=hq['b'+h]
    hq['y']=hq.x+hq['idx'+h]*hq.delta.fillna(0.)
    hq['z2']=hq.y+hq['fix'+h].fillna(0.)
    r['timing'][h]=[summary(hq,'y','x'),summary(hq,'z2','y')]
# also compare using the legacy mid basket, on matching July-calibrated lags.
old_lag=[]
for d in m.dates[23:]:
    tmp=pd.read_parquet(Path('/mnt/nas/bdeng/hft/experiments/20261219_arb_cells/out/rows')/f'day_{d}.parquet',columns=[K,'imp_lag'])
    old_lag.append(tmp.assign(T=d))
old_lag=pd.concat(old_lag)
ol=q.merge(old_lag,on=['T',K],validate='1:1')
ol=ol[(ol.imp_lag==ol.lag)&ol.old.notna()].copy()
ol['mid1']=ol.old+ol.B1-ol.B0
ol['mid2']=ol.mid1+ol.s2.fillna(0.)
r['mid_check']=[summary(ol,'mid1','old'),summary(ol,'mid2','mid1'),summary(ol,'B1','B0'),summary(ol)]
r['lag_zero']=summary(q,'B0','zero')
legacy=pd.read_parquet('legacy.parquet')
ov=a.merge(legacy[[K,'T','err','dC_bp']],on=[K,'T'])
ov['old_close']=ov.dC_bp-ov.err
r['bridge']={'same':summary(ov,'bclose','old_close'),'pre':summary(ov[ov.allowed],'bclose','old_close'),
             'low':summary(q,'bclose','B0'),'label_diff':int((abs(ov.dc-ov.dC_bp)>1e-7).sum())}
# Leave-one-index-out and known managers, using daily sums.
def leave(field):
    total=q.groupby('T').gain.agg(['sum','count'])
    out={}
    for name,s in q.dropna(subset=[field]).groupby(field):
        u=total.sub(s.groupby('T').gain.agg(['sum','count']),fill_value=0)
        out[name]=float((u['sum']/u['count']).mean())
    return out
r['leave']={}
for field in ['ix','mgr']:
    v=leave(field)
    pd.Series(v).to_csv(O/f'exclude_{field}.csv')
    r['leave'][field]=dict(n=len(v),min=min(v.values()),max=max(v.values()),coverage=int(q[field].notna().sum()))
r['worst']=q.nsmallest(5,'gain')[[K,'T','leader','dc','B1','S2','gain','mass']].to_dict('records')
print('primary',[(k,round(v['mae'],5)) for k,v in r['primary'].items()])
print('ci',r['ci'],'mid',r['mid_check'][1])

for cut in (.4,.5,.6,.7,.8,.9):
    q['g']=q.B1+q.s1.where(q.mass<=cut,0.).fillna(0.)
    r['sensitivity']['guard'+str(cut)]=summary(q,'g')
def experiment(label,**kw):
    delay=kw.get('delay',0)
    val=a.u.values
    b=a.B1
    cohort=low
    if delay:
        beta,trail,_=m.slopes(a,delay)
        b=a.B0+np.nan_to_num(beta)*a.idx1456
        val=(a.z-np.nan_to_num(beta)*a.idx_ret).where(a.allowed & a.valid).values
        cohort=a.paired&(trail<5)
    if label=='fixed':
        b=a.B0
        val=a.z.where(a.allowed&a.valid).values
    rows=[]
    for f in a.loc[cohort,K].unique():
        idx=m.groups[f]
        rows.extend(m.run_one(f,idx,m.target(idx,val),full=False,**kw))
    results=pd.DataFrame(rows).set_index('row')
    test=a[cohort].copy()
    test['parent']=b.loc[cohort]
    test['model']=test.parent+results.s2.reindex(test.index).fillna(0.)
    r['sensitivity'][label]=summary(test,'model','parent')
    if label=='fixed':
        tag=a[a.fund_code=='159915.SZ'].copy()
        tag['fixed_lead']=results.leader
        tag['fixed_inc']=results.negative & results.leader.eq('301308.SZ')
        tag['fixed_streak']=results.streak
        tag.to_csv(O/'jbl.csv',index=False)
        pre=tag[tag['T'].between(20260715,20260807)]
        assert pre.fixed_inc.sum()==17
        sc=tag[tag['T'].between(20260727,20260807)].copy()
        sc['chg']=m.Y[sc.t.values,m.jblid]
        r['jbl']=dict(fixed_first=int(pre.fixed_inc.sum()),robust_first=int((pre.leader.eq('301308.SZ')&pre.negative).sum()),
            corr=sc[['z','idx_ret','u','chg']].corr().to_dict(),last=json.loads(pre[['T','fixed_lead','leader','delta','streak']].to_json(orient='records')))
    print(label,r['sensitivity'][label]['gain'])
for key,kw in {'fixed':{},'lag1':dict(delay=1),'ret':dict(use_ret=True),'w5':dict(win=5),'w15':dict(win=15),
               'w20':dict(win=20),'p25':dict(frac=.25),'p75':dict(frac=.75)}.items():
    experiment(key,**kw)
(O/'evaluation.json').write_text(json.dumps(r,ensure_ascii=False,default=float,allow_nan=False))
print('stress',[(k,round(v['gain'],5)) for k,v in r['stress'].items()])
