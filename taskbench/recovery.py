"""Execution labels and training-only risk forecasts for million-share ETF sales."""
import json
import numpy as np
import polars as pl
from numba import njit
from .split import (CACHE,DIR,SIZE,MS,FEED,ENTRY,TRAIN,TEST,record,guard,load,replay,
                    fe,sha,dump)
from .split_flow import features,net
from .split_report import compare,verify

OUT = DIR.parent/'recovery-results'
STORE = CACHE.parent/'recovery'
ENDS = (0,100,500,1004,5900)
BASIC = ('bid_cover','ask_cover','imbalance','floor_cover','spread')
TARGETS = ('cover_1s','miss_1s','miss_6s','retry_miss_6s')


@njit(cache=True)
def liquidity(book,prices,limit,cutoff,consume):
    """Outstanding bid shares, including the subset newly submitted since the first IOC."""
    p = book.best[0]
    total = new = 0
    while p>=0 and prices[p]>=limit:
        h = book.head[0,p]
        while h>=0:
            q = book.rem[h]-book.taken[h]
            total += q
            if h>=cutoff:
                new += q
            if consume:
                consume -= fe._take_liquidity(book.rem,book.taken,h,consume)
            h = book.next[h]
        p -= 1
    return total,new


@njit(cache=True)
def trace(day,now,limits,size):
    """Replay the half-wait path, reserving consumed historical order IDs across tasks."""
    book = fe._book(day.n_orders,len(day.unique_prices))
    result = np.zeros((len(now),6,5),np.int64)
    k = rank = 0
    valid = False
    for j in range(len(now)):
        start = now[j]
        floor = limits[j]
        bid = floor+20
        cutoff = 0
        left = size
        for step in range(6):
            at = start-FEED if not step else start+ENTRY+ENDS[step-1]*MS
            while k<len(day.ts) and day.ts[k]<=at:
                ts = day.ts[k]
                first = k
                while k<len(day.ts) and day.ts[k]==ts:
                    if day.kind[k]==0:
                        rank += 1
                    fe._apply(book,day,k,True)
                    if book.unpriced[0]:
                        valid = False
                    k += 1
                flag = day.feed_flags[first]
                if flag:
                    valid = flag>0
            if step==1:
                cutoff = rank
            result[j,step,0] = left
            if not valid or book.unpriced[0]:
                continue
            if step==0:
                # Public decision book. No modeled queue debits may enter a factor.
                idx = book.best[0]
                while idx>=0 and day.unique_prices[idx]>=floor:
                    result[j,step,1] += book.depth[0,idx]
                    idx -= 1
                continue
            take = size//2 if step==1 else left if step>=4 else 0
            same,new = liquidity(book,day.unique_prices,bid,cutoff,0)
            avail,_ = liquidity(book,day.unique_prices,floor,cutoff,take)
            got = min(take,avail)
            result[j,step,1] = avail
            result[j,step,2] = same
            result[j,step,3] = new
            result[j,step,4] = got
            left -= got
    return result


def initial_gap(size,first,same):
    # A first slice may trade below the bid. Only unsold shares still need cover.
    return np.maximum(0,size-first-np.maximum(0,same-first))


def outcomes(day,p,arms):
    raw = trace(day,p['decision_ns'].to_numpy(),p['limit_raw'].to_numpy(),SIZE)
    # Price-preserving depth means the original decision bid or better.
    first = raw[:,1,4]
    remaining = SIZE-first
    needed = initial_gap(SIZE,first,raw[:,1,2])
    if np.any(raw[:,0,1]<p['bid_qty'].to_numpy()):
        raise ValueError('local depth unavailable')
    data = dict(task_id=p['task_id'],first_fill=first,initial_gap=needed)
    for step,t in enumerate(ENDS[1:],2):
        available,new = raw[:,step,2],raw[:,step,3]
        data[f'available_{t}'] = available
        data[f'new_{t}'] = new
        data[f'gap_{t}'] = np.maximum(0,raw[:,step,0]-available)
    half = arms['half_wait']
    for idx,key in ((1,'first_qty'),(4,'mid_qty'),(5,'last_qty')):
        np.testing.assert_array_equal(raw[:,idx,4],half[key].to_numpy())
    post,pnl = net(arms['half_post'])
    base,ref = net(arms['retry'])
    data.update(cover_1s=raw[:,4,2]>=remaining,miss_1s=raw[:,4,1]<remaining,
                miss_6s=post>0,retry_miss_6s=base>0,post_left=post,retry_left=base,
                gain_bp=pnl-ref)
    return pl.DataFrame(data),raw[:,0,1]/SIZE


def source(d,scope):
    guard('legacy',[d])
    path = CACHE/f'{d}_{scope}.parquet'
    manifest = json.loads((DIR/'checks.json').read_text())
    if sha(path)!=manifest['raw'][path.name]:
        raise ValueError('split cache drift')
    return pl.read_parquet(path)


def make(d):
    guard('legacy',[d])
    day,p = load(d)
    arms = {k[0]:a for k,a in source(d,'dense').partition_by('policy',as_dict=True).items()}
    if any(not a['task_id'].equals(p['task_id']) for a in arms.values()):
        raise ValueError('mismatched decision sets')
    labels,depth = outcomes(day,p,arms)
    x = features(day,p).with_columns(floor_cover=pl.Series(depth),
                    spread=pl.Series((p['ask_raw']-p['limit_raw']-20)/10))
    x.write_parquet(STORE/f'{d}_pre.parquet')
    labels.write_parquet(STORE/f'{d}_labels.parquet')
    print(d,len(labels),'matched half-wait',flush=True)
    return x,labels


def matrix(x,names,state=None):
    values = x.select(names).to_numpy().astype(float)
    if state is None:
        med = np.nanmedian(values,axis=0)
        filled = np.where(np.isfinite(values),values,med)
        state = dict(median=med.tolist(),scale=np.maximum(filled.std(0),1e-6).tolist())
    a = np.where(np.isfinite(values),values,state['median'])
    norm = np.clip((a-state['median'])/state['scale'],-5,5)
    return np.column_stack([np.ones(len(x)),norm]),state


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


def fit(x,y,names):
    a,scale = matrix(x,names)
    penalty = np.eye(a.shape[1])*10
    penalty[0,0] = 0
    weights = {}
    for key in TARGETS:
        b = np.zeros(a.shape[1])
        t = y[key].to_numpy().astype(float)
        if min(t.sum(),len(t)-t.sum())<5:
            raise ValueError('insufficient outcomes')
        for _ in range(50):
            prob = sigmoid(a@b)
            hessian = (a.T*(prob*(1-prob)))@a+penalty
            update = np.linalg.solve(hessian,a.T@(prob-t)+penalty@b)
            b -= update
            if np.max(abs(update))<1e-8:
                break
        else:
            raise ArithmeticError('logit did not converge')
        weights[key] = b.tolist()
    return dict(names=list(names),scale=scale,weights=weights)


def predict(x,model):
    a,_ = matrix(x,model['names'],model['scale'])
    return {k:sigmoid(a@b) for k,b in model['weights'].items()}


def gate(prob,threshold):
    # Require above-average price cover, below-average one-second shortage risk,
    # and no higher forecast of deadline failure than under full IOC and retries.
    return ((prob['cover_1s']>=threshold['cover_1s'])&(prob['miss_1s']<=threshold['miss_1s'])&
            (prob['miss_6s']<=prob['retry_miss_6s']))


def run():
    record('recovery_fit','legacy',TRAIN)
    OUT.mkdir(parents=True,exist_ok=True)
    STORE.mkdir(parents=True,exist_ok=True)
    train = [make(d) for d in TRAIN]
    x,y = (pl.concat(items) for items in zip(*train))
    models = dict(book=fit(x,y,BASIC),flow=fit(x,y,[k for k in x.columns if k!='task_id']))
    levels = {k:float(y[k].mean()) for k in TARGETS}
    dump(OUT/'model.json',dict(train=TRAIN,models=models,levels=levels))
    record('recovery_eval','legacy',TEST)
    for d in TEST:
        pre,out = make(d)
        prediction = {n:predict(pre,m) for n,m in models.items()}
        scores = {n+'_'+k:v for n,pr in prediction.items() for k,v in pr.items()}
        for n,pr in prediction.items():
            scores[n+'_switch'] = gate(pr,levels)
        pl.DataFrame(dict(task_id=pre['task_id'],**scores)).write_parquet(STORE/f'{d}_predictions.parquet')
        day,p = load(d)
        for scope,step in (('dense',1),('sparse',8)):
            for n in models:
                seq = p[::step]
                act = scores[n+'_switch'][::step]
                z = replay(day,seq,'half_post',switch=act)
                frame = pl.concat([seq,z],how='horizontal').with_columns(
                    policy=pl.lit(n),date=pl.lit(d),scope=pl.lit(scope))
                frame.write_parquet(STORE/f'{d}_{scope}_{n}.parquet')
                print(d,scope,n,act.sum(),flush=True)


if __name__=='__main__':
    run()
