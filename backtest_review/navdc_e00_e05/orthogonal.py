"""Post-hoc diagnostic. Residualize BOTH daily label and price changes on the same index window."""
from models import *
import models as m
m.prepare()
a=pd.read_parquet('all.parquet')
take=a.low & a.paired
zall=a.z.where(a.allowed & a.valid).values
rows=[]
for f in a.loc[take,K].unique():
    ids=m.groups[f]
    yy=m.target(ids,zall)
    xx=m.target(ids,a.idx_ret.values)
    last=-1;streak=0
    for i in ids:
        t=m.ts[i]
        if t<10 or (t,f) not in m.mem:
            streak=0; continue
        y=yy[t-10:t];x=xx[t-10:t]
        if not np.isfinite(y).all() or not np.isfinite(x).all() or x.std()<1:
            streak=0;continue
        names=m.mem[t,f]
        X=m.Y[t-10:t,names]
        Xc=X-X.mean(0)
        xc=x-x.mean()
        scale=xc@xc
        y0=y-y.mean()-(xc@y/scale)*xc
        slope=(xc@Xc)/scale
        X0=Xc-xc[:,None]*slope
        Z,mu,sd=standard(X0)
        b,_,it,j=lasso(Z,y0,.5,False)
        if it<0 or j<0:
            streak=0;continue
        j=np.argmax(abs(b))
        who=names[j]
        streak=(streak+1 if who==last else 1) if b[j]<0 else 0
        last=who
        mass=max(y0**2)/(y0@y0)
        shift=0.
        if streak>=3 and mass<=.5:
            v=m.intr[t,who,m.lags[i],4]-m.prev[t,who]
            adjusted=v-X[:,j].mean()-slope[j]*(a.at[i,'idx1456']-x.mean())
            shift=adjusted*line(X0[:,j],y0,False)[1]
        rows.append(dict(row=i,orth_lead=m.codes[who],neg=bool(b[j]<0),shift=shift,
            jbl_r=np.corrcoef(y0,X0[:,np.where(names==m.jblid)[0][0]])[0,1] if f=='159915.SZ' else None))
b=a.join(pd.DataFrame(rows).set_index('row'))
b['orth']=b.B1+b['shift'].fillna(0.)
q=b[take]
j=b[b.fund_code.eq('159915.SZ')&b['T'].between(20260715,20260810)]
def daymae(key):
    return float(abs(q.dc-q[key]).groupby(q['T']).mean().mean())
out=dict(mae=daymae('orth'),base=daymae('B1'),n=len(q),n_changed=int(sum(q.B1!=q.orth)),
        jbl_first=int(((j['T']<20260810)&j.neg&(j.orth_lead=='301308.SZ')).sum()),
        jbl=j[['T','orth_lead','neg','jbl_r']].to_dict('records'))
print(out)
q[[K,'T','orth_lead','neg','shift','B1','orth','dc']].to_parquet(O/'orthogonal.parquet')
(O/'orthogonal.json').write_text(json.dumps(out))
