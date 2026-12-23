"""Match the issuer filings to contemporaneous SZ manager and basket records."""
import pandas as pd, numpy as np, os, re, json
from pathlib import Path
O=Path(os.environ['OUT'])
A=O.parent/'navdc_1222_s7p2'
Q=Path.cwd().parent/'navdc_1222_s7p2'
u=pd.read_csv('filings.csv',dtype={'id':str,'code':str})
# Reviewed allocation rows only for managers present in this specific eligible universe.
# Page, price, lock in months, local PCF name and matching evidence on that page.
alloc={
 '1225464883':(12,560.,6,{'华夏基金管理有限公司':'203,571','易方达基金管理有限公司':'947,321','南方基金管理股份有限公司':'358,392'}),
 '1225479007':(13,34.68,6,{'汇添富基金管理股份有限公司':'1,064,013'}), # scanned page
 '1225489440':(29,5.66,6,{'易方达基金管理有限公司':'5.6614,545,934','汇添富基金管理股份有限公司':'5.665,706,711'}),
 '1225556702':(10,82.54,6,{'国泰基金':'管理有限公司363,460'})}
a=pd.read_parquet(A/'sparse.parquet').sort_values(['fund_code','T'])
days=sorted(a.loc[a['T'].between(20260803,20260828),'T'].unique())
hs={k:g for k,g in a.groupby('fund_code')}
rows=[]
assert len(u)==76 and u.selected.sum()==39
for row in u[u.selected].itertuples():
    if not 20260731<=row.date<days[-1]:continue
    ds=[d for d in days if d>row.date]
    d=ds[0]
    c=pd.read_parquet(Q/f'{d}_COMPONENT.parquet',filters=[('security_code','in',[row.code+'.SZ',row.code+'.SH',row.code+'.BJ'])])
    c=c[c.trade_date==d]
    g=a[(a['T']==d)&a.allowed&a.low&a.fund_code.isin(c.fund_code)]
    text=re.sub(r'[ \r\n\t]+','',Path(f'cninfo/{row.id}.txt').read_text())
    page,price,lock,confirmed=alloc.get(row.id,(None,None,None,{}))
    if confirmed and row.id!='1225479007':
        assert all(k+v in text.split('\f')[page-1] for k,v in confirmed.items())
    for t in g.itertuples():
        member=c[c.fund_code==t.fund_code].security_code.iloc[0]
        hist=hs[t.fund_code]
        prior=hist[(hist['T']<d)&hist.leader.notna()].tail(5)
        neg=(prior.leader.eq(member)&prior.trigger.eq(True)).any()
        rec=dict(issuer=row.code,name=row.name,id=row.id,published=row.date,T=d,etf=t.fund_code,mgr=t.mgr,
                 ann=t.mgr in confirmed,hist=bool(neg),both=bool(neg and t.mgr in confirmed),none=False,n_prior=len(prior),
                 seen=t.mgr in text if isinstance(t.mgr,str) else None,page=page,price=price,lock=lock)
        # Labels are not used to form either warning.
        future=hist.set_index('T').reindex(ds[:3])
        err=(future.dc-future.bclose-future.delta.fillna(0.)*future.idx_ret).where(future.valid.eq(True)&future.allowed.eq(True))
        for j in (1,3):
            z=err.iloc[:j]
            if len(z)==j and np.isfinite(z).all():
                rec[f'min{j}']=z.min()
                rec[f'abs{j}']=z.abs().max()
                rec[f'lead{j}']=next((i for i,v in enumerate(z,1) if v<=-10),None)
        rows.append(rec)
q=pd.DataFrame(rows)
q['manager_known']=q.mgr.notna()
q.loc[~q.manager_known,['ann','both']]=False  # placeholders excluded from every score
export=q.copy()
export[['ann','both']]=export[['ann','both']].astype('boolean')
export.loc[~q.manager_known,['ann','both']]=pd.NA
export.to_parquet(O/'events.parquet',index=False)
export.to_csv(O/'event_pairs.csv',index=False)
def score(v,j):
    y=v[f'min{j}']<=-10
    z=v[f'abs{j}']>=10
    s=dict(n=len(v),batches=v.id.nunique(),negative=int(y.sum()),absolute=int(z.sum()))
    for k in ['none','ann','hist','both']:
        x=v[k]
        s[k]=dict(alerts=int(x.sum()),batches=v[x].id.nunique(),tp=int((x&y).sum()),fp=int((x&~y).sum()),fn=int((~x&y).sum()),abs_tp=int((x&z).sum()))
    return s
r=dict(query=len(u),reports=int(u.selected.sum()),dated=int((u.selected&u.date.between(20260731,20260827)).sum()),
       candidates=len(q),unknown=int(q.mgr.isna().sum()),matched_batches=q.id.nunique())
for j in [1,3]:
    v=q[q.mgr.notna()&q[f'min{j}'].notna()]
    r[str(j)]=score(v,j)
    r['loo'+str(j)]={k:score(v[v.id!=k],j) for k in v.id.unique()}
r['alerts']=json.loads(export[q.manager_known&(q.ann|q['hist'])].to_json(orient='records'))
r['prior_short']=int((q.manager_known&(q.n_prior<5)).sum())
r['full_history']=score(q[q.manager_known&q.min3.notna()&(q.n_prior==5)],3)
r['per_batch']=json.loads(q[q.manager_known].groupby(['id','name']).agg(n=('etf','size'),n3=('min3','count'),alerts=('ann','sum'),history=('hist','sum'),tail3=('min3',lambda x:int((x<=-10).sum()))).reset_index().to_json(orient='records'))
r['filings']=json.loads(u.to_json(orient='records'))
r['evidence']=alloc
r['unscored']=q[q.mgr.notna()&q.min3.isna()].groupby('name').size().to_dict()
Path('events.json').write_text(json.dumps(r,ensure_ascii=False))
print({k:v for k,v in r.items() if k not in ['alerts','filings','evidence','loo1','loo3']})
print(q[q.ann|q['hist']|q.min3.le(-10)][['name','T','etf','ann','hist','min1','min3','abs3']].head(25).to_string())
