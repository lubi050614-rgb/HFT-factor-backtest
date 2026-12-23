"""Rolling exposure estimators. All returned coefficients are in bp per yuan."""
import numpy as np, pandas as pd, os,json
from pathlib import Path
from numba import njit
O=Path(os.environ['OUT'])
K='fund_code'
grid=['0931','1000','1100','1400','1456']
@njit(cache=True)
def line(x,y,robust):
    w=np.ones(len(x))
    a=b=0.
    for it in range(60):
        xm=(x*w).sum()/w.sum()
        ym=(y*w).sum()/w.sum()
        bnew=((x-xm)*w*(y-ym)).sum()/max(1e-16,(w*(x-xm)**2).sum())
        anew=ym-bnew*xm
        change=max(np.abs(a-anew),np.abs(b-bnew))
        a,b=anew,bnew
        if not robust or (it>0 and change<1e-9):break
        e=y-a-b*x
        scale=max(.5,1.4826*np.median(np.abs(e-np.median(e))))
        w=np.minimum(1.,1.345*scale/np.maximum(np.abs(e),1e-10))
    return a,b

@njit(cache=True)
def lasso(z,y,alpha=.5,robust=False):
    # columns already standardized. ISTA with coordinate updates, clipped gradient for Huber.
    n,p=z.shape
    h=1.345*max(.5,1.4826*np.median(np.abs(y-np.median(y)))) if robust else 1e100
    a=y.mean()
    if robust:
        for _ in range(120):
            shift=np.minimum(h,np.maximum(-h,y-a)).mean()
            a+=shift
            if np.abs(shift)<1e-10:break
    score=np.zeros(p)
    for j in range(p):
        for r in range(n):
            score[j]+=min(h,max(-h,y[r]-a))*z[r,j]/n
    lam=alpha*np.max(np.abs(score))
    b=np.zeros(p)
    e=y-a
    if lam<1e-10:return b,a,0,-1
    g=np.empty(n)
    for it in range(3000):
        da=0.
        for r in range(n):
            g[r]=min(h,max(-h,e[r]))
            da+=g[r]/n
        err=np.abs(da);idx=-1;inc=da
        for j in range(p):
            q=b[j]
            for r in range(n):q+=z[r,j]*g[r]/n
            mv=max(0.,q-lam)+min(0.,q+lam)-b[j]
            if np.abs(mv)>err:
                err=np.abs(mv);idx=j;inc=mv
        if err<1e-6:
            return b,a,it,np.argmax(np.abs(score))
        if idx<0:
            a+=inc
            e-=inc
        else:
            b[idx]+=inc
            for r in range(n):e[r]-=inc*z[r,idx]
    return b,a,-1,np.argmax(np.abs(score))

@njit(cache=True)
def standard(x):
    n,p=x.shape
    z=np.zeros((n,p))
    mu=np.zeros(p);sd=np.zeros(p)
    for j in range(p):
        m=0.
        for i in range(n):m+=x[i,j]/n
        s=0.
        for i in range(n):s+=(x[i,j]-m)**2
        if not s>1e-14 or not np.isfinite(s):continue
        mu[j]=m
        sd[j]=np.sqrt(s/n)
        for i in range(n):z[i,j]=(x[i,j]-m)/sd[j]
    return z,mu,sd

def setup():
    global dates,mem,Y,prev,intr,codes,df,groups
    mat=np.load('matrix.npz')
    Y,prev,intr,codes=(mat[k] for k in ('Y','prev','intr','codes'))
    mem=pd.read_pickle('members.pkl')
    df=pd.read_parquet('audit.parquet').sort_values([K,'T']).reset_index(drop=True)
    dates=sorted(df['T'].unique().tolist())
    groups={f:g.index.to_numpy() for f,g in df.groupby(K)}
def slopes(frame,delay=0):
    a=frame
    tm=a.t.values
    dx=a.idx_ret.values
    dz=a.z.values
    good=(a.valid & a.allowed & np.isfinite(a.z)).values
    cash=np.where(a.valid,np.minimum(abs(a.dc),30.),np.nan)
    beta=np.full(len(a),np.nan)
    fixed=beta.copy()
    trail=beta.copy()
    for f,idx in groups.items():
        fit=np.nan
        samples=[];dcs=[]
        for i in idx:
            cutoff=tm[i]-1-delay
            if cutoff>=0:
                h=idx[np.searchsorted(tm[idx],cutoff,side='left')]
                if tm[h]==cutoff:
                    if good[h]:samples.append(h)
                    if np.isfinite(cash[h]):dcs.append(cash[h])
            if len(dcs)>=10:trail[i]=np.mean(dcs[-20:])
            if len(samples)>=15:
                ids=np.array(samples[-20:])
                if dx[ids].std()>=1:
                    beta[i]=line(dx[ids],dz[ids],True)[1]
            if tm[i]==22+delay: # July 31 or delayed equivalent uses all data through July 30
                use=[j for j in samples if tm[j]<=21]
                if len(use)>=15 and dx[use].std()>=1:
                    fit=line(dx[use],dz[use],True)[1]
            fixed[i]=fit
    return beta,trail,fixed

def run_one(f,idx,us,win=10,frac=.5,use_ret=False,delay=0,full=True,asof=None):
    # Entire prediction at t depends on previously published labels only.
    leads=np.full(3,-1); lengths=np.zeros(3,dtype=int)
    rows=[]
    for i in idx:
        t=int(ts[i]); end=t-delay
        if asof is not None and t>asof:break
        if end<win or not eligibility[i] or (t,f) not in mem:
            lengths[:]=0
            continue
        y=us[end-win:end]
        if not np.isfinite(y).all() or y.std()<1e-8:
            lengths[:]=0
            continue
        ids=mem[t,f]
        if not len(ids):
            lengths[:]=0
            continue
        x=Y[end-win:end,ids]
        current=intr[t,ids,lags[i],:].astype('f8')-prev[t,ids,None]
        if use_ret:
            x=x/prev[end-win:end,ids]*1e4
            current=current/prev[t,ids,None]*1e4
        Z,mu,sd=standard(x)
        b,a,steps,cj=lasso(Z,y,frac)
        if steps<0 or cj<0:
            lengths[:]=0
            continue
        j=int(np.argmax(abs(b)))
        mass=max((y-y.mean())**2)/sum((y-y.mean())**2)
        result=dict(row=i,leader=codes[ids[j]],mass=mass,nnz=int(sum(abs(b)>1e-7)),
                    ncols=int((sd>0).sum()),nraw=len(ids),scaled=b[j],s0=0.,s1=0.,s2=0.,
                    u_median=np.median(y),c1=0.,s3=0.,slope=0.,intercept=0.,
                    jbl_ever=False,negative=b[j]<0,steps=steps)
        for h in grid:result['fix'+h]=0.
        if full:
            use=abs(b)>1e-7
            s0=a+((current[use,-1]-mu[use])/sd[use])@b[use]
            result['s0']=s0 if np.isfinite(s0) else 0.
            result['jbl_ever']=bool((ids[use]==jblid).any())
            bh,ah,it,_=lasso(Z,y,frac,True)
            rj=int(np.argmax(abs(bh)))
            result['huber_fail']=it<0
            picks=[(j,b[j]),(cj,Z[:,cj]@y),(rj,bh[rj] if it>=0 else 0.)]
        else:picks=[(j,b[j])]
        for m,(u,direction) in enumerate(picks):
            sec=ids[u]
            lengths[m]=(lengths[m]+1 if leads[m]==sec else 1) if direction<0 else 0
            leads[m]=sec
            fire=bool(lengths[m]>=3)
            if m==0:
                result.update(streak=int(lengths[0]),trigger=fire,guard=bool(fire and mass<=.5))
            if not fire:continue
            a0,bb=line(x[:,u],y,m==2)
            pred=a0+bb*current[u]
            pred[~np.isfinite(pred)]=0.
            if m==0:
                result.update(slope=bb,intercept=a0,s1=pred[-1],s2=pred[-1] if mass<=.5 else 0.,
                              missing=bool(not np.isfinite(current[u,-1])))
                for h,v in zip(grid,pred):result['fix'+h]=v if mass<=.5 else 0.
            if m==1 and mass<=.5:result['c1']=pred[-1]
            if m==2:result['s3']=pred[-1]
        rows.append(result)
    return rows

def prepare():
    global ts,eligibility,lags,jblid
    setup()
    ts=df.t.to_numpy();eligibility=df.allowed.to_numpy()
    lags=df.lag.to_numpy()//3
    jblid=int(np.where(codes=='301308.SZ')[0][0])
def target(idx,res):
    us=np.full(len(dates),np.nan)
    us[ts[idx]]=res[idx]
    return us
def horizon_test():
    # Mutate labels including NAV, cash, subsequent PCF and subsequent intraday matrix.
    global groups
    orig=groups
    groups={k:orig[k] for k in ['159915.SZ','512200.SH','159780.SZ']}
    logs=[]
    for cutoff in (20260803,20260810,20260814):
        a=df.copy()
        for hit in [False,True]:
            if hit:
                a.loc[a['T']>=cutoff,['nav','z','dc','idx_ret','newV','C']]+=10000
                a.loc[a['T']>cutoff,['E','V','idx1456']]+=5000
                a.loc[a['T']>cutoff,'allowed']=False
            beta,trail,_=slopes(a)
            res=(a.z-a.idx_ret*np.nan_to_num(beta)).where(a.valid&a.allowed).values
            if not hit:
                bet0=beta; tr0=trail
            else:
                mask=a['T']<=cutoff
                for u,v in [(bet0,beta),(tr0,trail)]:assert np.allclose(u[mask],v[mask],equal_nan=True)
            end=dates.index(cutoff)
            save=Y[end:].copy();savei=intr[end+1:].copy()
            if hit:
                Y[end:]=1234
                intr[end+1:]=5678
            check=[r for f,idx in groups.items() for r in run_one(f,idx,target(idx,res),asof=end)]
            if hit:
                assert json.dumps(check,default=float,sort_keys=True)==old
                Y[end:]=save;intr[end+1:]=savei
                logs.append([cutoff,len(check)])
            else:old=json.dumps(check,default=float,sort_keys=True)
    groups=orig
    return logs

def main():
    prepare()
    tests=horizon_test()
    print('horizon',tests)
    beta,trail,fixed=slopes(df)
    df['trail']=trail
    df['delta']=beta
    df['beta_july']=fixed
    df['half_delta']=.5*(df.delta+df.groupby('T').delta.transform('median'))
    df['low']=df.trail<5
    df['u']=(df.z-df.idx_ret*df.delta.fillna(0.)).where(df.allowed & df.valid)
    df['B0']=df.b1456
    df['B1']=df.B0+df.delta.fillna(0.)*df.idx1456
    df['July']=df.B0+df.beta_july.fillna(0.)*df.idx1456
    df['half']=df.B0+df.half_delta.fillna(0.)*df.idx1456
    df['paired']=df.allowed&df.valid&df.B1.notna()&(df['T']>=20260803)
    df.to_parquet(O/'baseline.parquet')
    rows=[]
    allres=df.u.values
    for k,(f,idx) in enumerate(groups.items()):
        if df.allowed.values[idx].any():
            rows.extend(run_one(f,idx,target(idx,allres)))
        if k%300==0:print('funds',k,len(rows))
    s=pd.DataFrame(rows).set_index('row')
    a=df.join(s)
    for col in ['s0','s1','s2','s3','c1','u_median']:
        a[col.upper() if col!='u_median' else 'C2']=a.B1+a[col].fillna(0.)
    a.to_parquet('all.parquet')
    a.to_parquet(O/'sparse.parquet')
    print('rows',len(a),len(s),s.huber_fail.sum())
    (O/'horizon.json').write_text(json.dumps(tests))
    q=a[a.paired&a.low]
    print('main',len(q),q.fund_code.nunique(),q.guard.sum())
    for col in ['B0','B1','S0','S1','S2','S3','C1','C2']:
        print(col,abs(q[col]-q.dc).groupby(q['T']).mean().mean())
if __name__=='__main__':main()
