"""Independent positive-x episodes, sampled paths, ex-post diagnostic labels."""
import numpy as np,pandas as pd,json,os
from pathlib import Path
O=Path(os.environ['OUT'])
K=['T','fund_code']
G=K+['dir']
c=pd.read_parquet('coverage.parquet')
truth=pd.read_parquet('truth.parquet')
days=sorted(c.loc[c.clean,'T'].unique())
def load(prefix):
    return pd.concat([pd.read_parquet(f'{prefix}{d}.parquet') for d in days],ignore_index=True)
e,f=load('e'),load('f')
common=e.merge(f,on=G+['st'],suffixes=('','_100'))
assert (common.xnet0==common.xnet0_100).all()
e['w']=e.st
f=f.sort_values(G+['st']).reset_index(drop=True)
f['w']=f.groupby(G).st.diff().ne(2).cumsum()
# Session break cannot generate an adjacent pair because st omits each .900 endpoint.
assert (f.groupby('w').st.agg(lambda s:s.min()<143997<=s.max()).sum()==0)
def usable(u,col):
    return u.eligible & ~u.k.isin([0,120]) & np.isfinite(u[col]) & np.isfinite(u['corr'])
out=dict(pool=len(c),excluded=sorted(set(c['T'])-set(days)),dates=days,clean=int(c.clean.sum()),archive=int(c.archive.sum()),
         complete=int(c.series.sum()),first_raw=len(e),full_raw=len(f),matched=len(common),
         mid_checks=int(e[~e.boundary & (e.k>0)].mid_diff.count()),paths=int((c.archive.eq(True)&c.has_path.eq(True)).sum()))
summ={}
details=[]
def rate(a,b):
    return a/b if b else None
def stats(q):
    a,b,y=[q[k].values for k in ['a','b','y']]
    v=dict(n=len(q),truth=int(y.sum()),funds=q.fund_code.nunique(),days=q['T'].nunique(),
           add=int((~a&b).sum()),drop=int((a&~b).sum()),good_add=int((~a&b&y).sum()),good_drop=int((a&~b&~y).sum()))
    for k,hit in enumerate([a,b]):
        fp=int((hit&~y).sum());fn=int((~hit&y).sum())
        loss=q.margin.abs().where(hit!=y,0.)
        v['B'+str(k)]=dict(opens=int(hit.sum()),fp=fp,fn=fn,false_share=rate(fp,int(hit.sum())),miss_share=rate(fn,int(y.sum())),
                           bias=q['bias'+str(k)].mean(),loss=float(loss.sum()),per_window=loss.mean())
    day=q.groupby('T').gain.sum().reindex(days,fill_value=0.)
    v.update(gain=day.sum(),wins=int((day>0).sum()),worse=int((day<0).sum()),drop2=day.sum()-day.nlargest(2).sum())
    return v
def score(u,tag,col,x,h,exact=False):
    q=u[usable(u,col)].copy()
    s=2*q.dir.astype(int)-1
    q['a']=q[x]+s*q[col]>h
    q['b']=q[x]+s*(q[col]+q['corr'])>h
    q=q.merge(truth,on=K,how='left',validate='m:1')
    valid=q.valid&np.isfinite(q.dc)
    missing=int((~valid).sum())
    q=q[valid].copy()
    s=2*q.dir.astype(int)-1
    q['margin']=q[x]+s*q.dc-h
    q['y']=q.margin>0
    q['bias0']=s*(q[col]-q.dc)
    q['bias1']=q.bias0+s*q['corr']
    q['gain']=q.margin*(q.b.astype(int)-q.a.astype(int))
    key=f'{tag}_{col}_{h}'
    z=dict(missing=missing)
    if exact:
        # Keep every independent model/oracle trigger. Compare both on their common clock.
        starts=[]
        for m in ['a','b','y']:
            v=q[m]&(~q[m].shift(fill_value=False)|q.w.diff().ne(0)|q.st.diff().ne(2))
            starts.append(v)
            q['start_'+m]=v
        z['points']=stats(q)
        z['starts']=[int(v.sum()) for v in starts]
        first=pd.DataFrame({m:q[q[m]].groupby('w').st.min() for m in ['a','b','y']})
        z['timing']={}
        for d in [0,1]:
            t=first.reindex(q.loc[q.dir==d,'w'].unique())
            z['timing'][str(d)]=dict(add=int((t.a.isna()&t.b.notna()).sum()),drop=int((t.b.isna()&t.a.notna()).sum()),
                                     earlier=int((t.b<t.a).sum()),later=int((t.b>t.a).sum()),same=int((t.a==t.b).sum()))
        q.to_parquet(f'points_{key}.parquet',index=False)
        q=q[np.logical_or.reduce(starts)].copy()
        z['start_union']=stats(q)
        q=q.drop_duplicates('w')
    for name,v in [('all',q),('create',q[q.dir==0]),('redeem',q[q.dir==1]),('ex_jbl',q[~q.jbl]),('ex_159915',q[q.fund_code!='159915.SZ'])]:
        z[name]=stats(v)
    z['day_gain']=q.groupby('T').gain.sum().reindex(days,fill_value=0).tolist()
    z['day_mean']=q.groupby('T').gain.mean().reindex(days).tolist()
    z['top']=q.groupby(['T','fund_code']).gain.sum().sort_values(key=abs,ascending=False).head(6).reset_index().values.tolist()
    z['zero_fill']=int((q['corr']==0).sum())
    summ[key]=z
    print(key,len(q),z['all']['add'],z['all']['drop'],round(z['all']['gain'],3),z['all']['wins'],z['all']['worse'])
    if h==10 and col=='B0':
        q['sample']=tag
        details.append(q)
for h in [10,5]:
    for col in ['B0','mid']:
        score(e,'first',col,'xnet0',h)
        score(e[e.same],'peak',col,'peak',h)
        score(f,'full',col,'xnet0',h,True)
# Bounds for peak sensitivity on windows spanning observable minute boundaries.
# B1 and B0 can disagree only when one threshold is crossed. Unobserved minute values are not imputed.
out['cross']=int((usable(e,'B0')&~e.same).sum())
out['first_observed']=int(usable(e,'B0').sum())
out['full_observed']=int(usable(f,'B0').sum())
out['full_funds']=c[c.series.eq(True)].fund_code.value_counts().to_dict()
out['outcomes']=summ
w=pd.concat(details,ignore_index=True)
w.to_parquet(O/'windows.parquet',index=False)
c.to_parquet(O/'coverage.parquet',index=False)
q=w[w['sample']=='first'].copy()
q['same']=q.same.astype(bool)
day=q.groupby('T').gain.mean().reindex(days)
rng=np.random.default_rng(1222)
# Moving blocks on retained days. Missing audit days stay excluded.
n=len(day)
i=(rng.integers(0,n-4,(5000,4,1))+np.arange(5)).reshape(5000,-1)[:,:n]
out['day_equal']=[day.mean(),*np.quantile(day.values[i].mean(axis=1),[.025,.975])]
out['drop_563300']=q[q.fund_code!='563300.SH'].gain.sum()
out['etf_day_equal']=q.groupby(K).gain.mean().groupby(level=0).mean().mean()
out['case']=q[(q.fund_code=='563300.SH')&(q.a!=q.b)].groupby(['T','dir']).agg(count=('gain','size'),gain=('gain','sum'),dc=('dc','first'),cmin=('corr','min'),cmax=('corr','max')).reset_index().to_dict('records')
out['target']=stats(q[q.fund_code=='159915.SZ'])
u=q[~q.same].copy()
s=2*u.dir.astype(int)-1
margin=u.peak+s*u.dc-10
def hit(k):
    lo=(u[k]|(u.peak+u['lo'+str(int(k=='b'))]>10)).astype(int)
    hi=lo.where(lo.eq(1),((u.peak+u['hi'+str(int(k=='b'))]>10)|u['hi'+str(int(k=='b'))].isna()).astype(int))
    return lo,hi
a0,a1=hit('a')
b0,b1=hit('b')
L=(b0-a1)*margin
H=(b1-a0)*margin
bounds=pd.DataFrame({'T':u['T'],'lo':np.minimum(L,H),'hi':np.maximum(L,H)})
base=w[w['sample']=='peak'].groupby('T').gain.sum()
bounds=bounds.groupby('T').sum().reindex(days,fill_value=0).add(base,axis=0)
out['bounds']={'unresolved':int(((a0!=a1)|(b0!=b1)).sum()),'all':bounds.sum().tolist(),'ex04':bounds.drop(20260804).sum().tolist()}
v=q[q.same].merge(w[w['sample']=='peak'][G+['st','a','b']],on=G+['st'],suffixes=('','p'),validate='1:1')
assert (~v.a|v.ap).all() and (~v.b|v.bp).all()
t=v[v.ap&v.bp]
out['timing']={k:dict(earlier=int((g.b&~g.a).sum()),later=int((g.a&~g.b).sum()),equal=int((g.a&g.b).sum()),unknown=int((~g.a&~g.b).sum())) for k,g in [('create',t[t.dir==0]),('redeem',t[t.dir==1])]}
print(out['bounds'],out['day_equal'],out['timing'],out['drop_563300'],out['etf_day_equal'])
print(out['target'])
out['counts_by_day']=c.groupby('T').size().to_dict()
pd.concat(details).to_parquet('scored.parquet',index=False)
Path('results.json').write_text(json.dumps(out,default=lambda x:x.item(),ensure_ascii=False))
