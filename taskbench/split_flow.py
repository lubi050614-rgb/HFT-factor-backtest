"""Training-only, one-feature routing between full IOC with retries and a 50% first slice."""
import numpy as np
import polars as pl
from .split import (CACHE,DIR,MS,FEED,TRAIN,TEST,REF,record,guard,load,replay,
                    SIZE,economics,local_features,dump,sha)


def features(day,p):
    end = p['decision_ns'].to_numpy()-FEED
    now,_ = local_features(day,end)
    b,a = now[:,2],now[:,3]
    out = dict(task_id=p['task_id'],bid_cover=b/SIZE,ask_cover=a/SIZE,imbalance=(b-a)/(a+b))
    for window in (100,1000):
        start = end-window*MS
        before,_ = local_features(day,start)
        # Only the open-left, closed-right exchange window is visible to this decision.
        i = np.searchsorted(day.ts,start,side='right')
        j = np.searchsorted(day.ts,end,side='right')
        continuous = np.isfinite(before[:,0])
        def volume(mask):
            prefix = np.r_[0,np.cumsum(day.volume*mask,dtype=np.int64)]
            return np.where(continuous,prefix[j]-prefix[i],np.nan)
        order = day.kind==0
        print_row = (~order)&(day.trade_code==0)
        cancelled = (~order)&(day.trade_code!=0)
        buys = volume(print_row&(day.bs_flag==0))
        sells = volume(print_row&(day.bs_flag==1))
        bid_cxl = volume(cancelled&(day.bid_slot>=0))
        ask_cxl = volume(cancelled&(day.ask_slot>=0))
        adds = volume(order&(day.side==0))-volume(order&(day.side==1))
        for name,x in dict(trade_net=buys-sells,cancel_net=ask_cxl-bid_cxl,arrival_net=adds,
                           order_net=adds+ask_cxl-bid_cxl,
                           bid_change=np.where(now[:,0]==before[:,0],b-before[:,2],np.nan),
                           ask_change=np.where(now[:,1]==before[:,1],a-before[:,3],np.nan)).items():
            out[f'{name}_{window}ms'] = x/SIZE
    return pl.DataFrame(out)


def net(frame):
    q = frame.select(pl.sum_horizontal('first_qty','post_qty','mid_qty','last_qty')).to_series().to_numpy()
    mark,ref = (frame[k].to_numpy() for k in ('end_mid','ref_px'))
    left,fees,pnl = economics(q,frame['value_raw'].to_numpy(),SIZE,mark,ref)
    return left,pnl*1e4/(SIZE*ref)


def pick(table):
    # Isolated routing estimate across continuous policy paths, used ONLY as a training proxy.
    # Fallback is the complete retry policy. Reject any variant with more incomplete tasks.
    target = table['gain'].to_numpy()
    incomplete = table['extra'].to_numpy()
    tests = []
    for name in table.columns:
        if name in ('task_id','gain','extra'):
            continue
        x = table[name].to_numpy()
        for q in (.25,.5,.75):
            cut = float(np.nanquantile(x,q))
            for comparison in ('lt','gt'):
                take = (x<cut if comparison=='lt' else x>cut)&np.isfinite(x)
                n = int(take.sum())
                gain = float(target[take].sum()/len(x))
                diff = int(incomplete[take].sum())
                tests.append(dict(name=name,quantile=q,cut=cut,comparison=comparison,n=n,
                                  proxy_bp=gain,extra_unfinished=diff,eligible=(
                                  min(n,len(x)-n)>=100 and gain>0 and diff<=0)))
    feasible = [r for r in tests if r['eligible']]
    return tests,max(feasible,key=lambda r:r['proxy_bp'],default=None)


def routing(pre,rule):
    if rule is None:
        return np.zeros(len(pre),bool)
    x = pre[rule['name']].to_numpy()
    return np.isfinite(x)&(x<rule['cut'] if rule['comparison']=='lt' else x>rule['cut'])


def fit():
    record('split_train','legacy',TRAIN)
    blocks = []
    hashes = {}
    for d in TRAIN:
        guard('legacy',[d])
        day,p = load(d)
        pre = features(day,p)
        path = CACHE/f'{d}_dense.parquet'
        df = pl.read_parquet(path)
        hashes[d] = sha(path)
        arms = [df.filter(pl.col('policy')==k) for k in ('retry','half_post')]
        if any(not r['task_id'].equals(p['task_id']) or not r['sent'].min() for r in arms):
            raise ValueError('training support')
        (l0,v0),(l1,v1) = map(net,arms)
        diff = l1-l0
        gain = v1-v0-5*diff/SIZE
        blocks.append(pre.with_columns(gain=pl.Series(gain),extra=pl.Series(
            (l1>0).astype(int)-(l0>0).astype(int))))
    trials,rule = pick(pl.concat(blocks))
    pl.DataFrame(trials).write_csv(DIR/'train.csv')
    dump(DIR/'rule.json',dict(fit=TRAIN,hashes=hashes,rule=rule))
    print('training rule',rule,flush=True)
    return rule


def run():
    rule = fit()
    record('split_route','legacy',TEST)
    for d in TEST:
        guard('legacy',[d])
        day,p = load(d)
        pre = features(day,p)
        pre.write_parquet(CACHE/f'{d}_flow.parquet')
        for scope,step in [('dense',1),('sparse',8)]:
            frame = p[::step]
            switch = routing(pre[::step],rule)
            z = replay(day,frame,'half_post',switch=switch)
            parts = pl.concat([frame,z],how='horizontal').with_columns(
                policy=pl.lit('trained'),date=pl.lit(d),scope=pl.lit(scope))
            parts.write_parquet(CACHE/f'{d}_{scope}_trained.parquet')
            print(d,scope,int(switch.sum()),flush=True)


if __name__=='__main__':
    run()
