"""Negative controls. Post-beta injection isolates the sparse component."""
from models import *
import models as m
import numba
from numba import prange
numba.set_num_threads(min(3,numba.config.NUMBA_NUM_THREADS))
@njit(cache=True,parallel=True)
def repeat(Z, ys):
    out=np.empty((len(ys),3))
    for k in prange(len(ys)):
        y=ys[k]
        out[k,0]=-1
        out[k,1]=0
        out[k,2]=0
        if not np.isfinite(y).all() or y.std()<1.e-8:continue
        b,_,it,_=lasso(Z,y,.5,False)
        if it<0:continue
        j=np.argmax(np.abs(b))
        if b[j]>=0:continue
        out[k,0]=j
        u=(y-y.mean())**2
        out[k,1]=np.max(u)/u.sum()<=.5
        out[k,2]=b[j]
    return out

def controls():
    m.prepare()
    a=pd.read_parquet('all.parquet')
    assert a.index.equals(m.df.index)
    low=a.paired & a.low
    rng=np.random.default_rng(20261222)
    # Permute 8 complete 5-session blocks, shared across the cross section.
    perms=np.stack([np.r_[0,1,(np.arange(2,42).reshape(8,5)[rng.permutation(8)]).ravel(),42] for _ in range(200)])
    cnt=np.zeros((201,4))
    inject=[]; episodes=[]
    labels=[(duration,w,shock) for duration in (10,20) for w in (0,.001,.003,.005) for shock in (0,-15.,15.)]
    for k,f in enumerate(sorted(a.loc[low,K].unique())):
        ii=m.groups[f]
        val=m.target(ii,a.u.values)
        pick=m.mem.get((22,f),np.array([],int))
        # Synthetic samples require complete paths and stable membership during the injected interval.
        avail=np.isfinite(val).all() and all((t,f) in m.mem for t in range(21,43))
        if avail:
            pool=pick[np.isfinite(m.Y[22:42,pick]).all(0)]
            for t in range(23,43):pool=np.intersect1d(pool,m.mem[t,f])
            avail=len(pool)>0
        vals=np.vstack([val,val[perms]])
        if avail:
            truth=int(rng.choice(pool))
            mat=np.tile(val,(len(labels),1))
            for i,(duration,w,shock) in enumerate(labels):
                mat[i,22:22+duration]-=w*1e4*m.Y[22:22+duration,truth]/m.prev[22,truth]
                mat[i,22+duration//2]+=shock
            vals=np.vstack([vals,mat])
        streak=np.zeros(len(vals),int)
        lead=np.full(len(vals),-1)
        last=np.zeros(len(vals),bool)
        trace=[]
        for row in ii:
            t=m.ts[row]
            if t<21:continue
            if (t,f) not in m.mem:
                streak[:]=0; last[:]=False
                continue
            ids=m.mem[t,f]
            if not len(ids):continue
            Z,_,_=standard(m.Y[t-10:t,ids])
            out=repeat(Z,np.ascontiguousarray(vals[:,t-10:t]))
            winner=np.where(out[:,0]>=0,ids[out[:,0].astype(int)],-1)
            streak=np.where(winner<0,0,np.where(lead==winner,streak+1,1))
            lead=winner
            fire=(streak>=3)&(out[:,1]==1)
            if low.iloc[row]:
                cnt[:,0]+=1
                cnt[:,1]+=fire[:201]
                cnt[:,2]+=(fire & ~last)[:201]
                cnt[:,3]+=(streak[:201]>=3)
                if fire[0]:
                    episodes.append(dict(fund_code=f,T=m.dates[t],stock=m.codes[winner[0]],new=not last[0],
                        gain=abs(a.at[row,'dc']-a.at[row,'B1'])-abs(a.at[row,'dc']-a.at[row,'S2'])))
            if avail and t>=23:
                trace.append(np.where(fire[201:],winner[201:],-1))
            last=fire
        if avail:
            tr=np.asarray(trace).T
            for signal,(duration,w,shock) in zip(tr,labels):
                hit=signal[:duration]==truth
                wrong=(signal[:duration]>=0)&~hit
                inject.append(dict(fund=f,stock=m.codes[truth],duration=duration,w=w,shock=shock,hit=bool(hit.any()),
                    first=int(np.argmax(hit)+1) if hit.any() else None,wrong=bool(wrong.any()),days=int(hit.sum()),
                    post_days=int((signal[duration:]>=0).sum())))
        if k%100==0:print('controls',k)
    pd.DataFrame(episodes).to_parquet(O/'episodes.parquet')
    inj=pd.DataFrame(inject)
    inj.to_parquet(O/'injections.parquet')
    ss=inj.groupby(['duration','w','shock']).agg(n=('hit','size'),hit=('hit','mean'),delay=('first','median'),wrong=('wrong','mean'),days=('days','mean'),post=('post_days','mean')).reset_index()
    ss.to_csv(O/'recovery.csv',index=False)
    np.savetxt(O/'permuted.csv',cnt,delimiter=',')
    print('active',cnt[0],np.mean(cnt[1:],axis=0))
    print(ss[ss.shock==0].round(3).to_string(index=False))
    print('original',a[low].guard.sum())
    assert cnt[0,1]==a[low].guard.sum()
    result=dict(real=cnt[0].tolist(),perm_mean=cnt[1:].mean(0).tolist(),q95=np.quantile(cnt[1:],.95,axis=0).tolist(),
        greater_equal=int((cnt[1:,1]>=cnt[0,1]).sum()),injection=json.loads(ss.to_json(orient='records')))
    (O/'controls.json').write_text(json.dumps(result))
if __name__=='__main__':controls()
