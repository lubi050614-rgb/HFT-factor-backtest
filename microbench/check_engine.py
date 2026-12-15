"""Compare virtual orders with the unmodified general event loop."""
import numpy as np
import polars as pl
from numba import njit
from hft_platform import fast_engine as fe
from .execution import raw_day, midnight, NS
from .protocol import CACHE, OUT, SZ, TEST, TRAIN, PROFILES, TTL_MS, dump


@njit(cache=True)
def schedule(ev,now,pos,cash,bid,ask,qb,qa,lb,la,ts,tp,tq,oid,os,st,rq,rp,
             ids,sides,prices,rem,n,state,params,cmds):
    if ev != fe.EV_TIMER:
        return 0
    sec = now//1_000_000_000
    i = int(state[0])
    count = int(params[0])
    while i<count and params[2+3*i]<sec:
        i += 1
    state[0] = i
    if i<count and params[2+3*i]==sec:
        for s in range(2):
            cmds[s] = (fe.CMD_NEW,s,int(params[3+3*i+s]),int(params[1]),fe.TIF_GTX)
        state[1+int(state[-1])] = i
        state[-1] += 1
        state[0] = i+1
        return 2
    if i>0 and sec-params[2+3*(i-1)]>=TTL_MS//1000:
        for j in range(n):
            cmds[j] = (fe.CMD_CANCEL,0,0,ids[j],0)
        return n
    return 0


def compare(day, date, code, delay, size):
    labels = pl.read_parquet(CACHE/'execution'/f'{date}_{code}.parquet').filter(
        (pl.col('delay_ms')==delay)&(pl.col('size')==size)).sort('ts_ms','side',descending=[False,True])
    t = midnight(date)+labels['ts_ms'].to_numpy()[::2]*10**6
    if np.any(t%NS):
        raise ValueError('timer requires whole seconds')
    limit = np.rint(labels['limit_px'].to_numpy()*10000).reshape(-1,2)
    params = np.r_[len(t),size,np.column_stack([t//NS,limit]).ravel()]
    res = fe.run_fast_strategy(day,schedule,params,np.zeros(len(t)+2),aligned_timer=True,
        base_inventory=12_000_000,initial_cash=100_000_000,
        risk=dict(stale_ns=600*NS,depth_crit_ratio=0.,spread_warn_ticks=1000,
                  spread_burst_ticks=1000,cooldown_ns=0,max_position=50_000_000),
        execution=dict(equity_grid_ns=NS,entry_latency_ns=delay*10**6))
    state = res['state']
    used = state[1:1+int(state[-1])].astype(int)
    amounts = np.zeros((len(t),2),int)
    first = np.zeros_like(amounts)
    for tr in res['trades']:
        k,s = divmod(tr['order_id']-1,2)
        i = used[k]
        amounts[i,s] += tr['qty']
        if not first[i,s]:
            first[i,s] = tr['exchange_ts']
    wait = (first-t[:,None]-delay*10**6)/1e6
    expected = labels['filled'].to_numpy().reshape(-1,2)
    diffs = (expected!=amounts)|((expected>0)&(wait!=labels['wait_ms'].to_numpy().reshape(-1,2)))
    return dict(date=date,code=code,delay=delay,size=size,planned=len(t)*2,
                submitted=len(used)*2,mismatch=int(diffs[used].sum()),
                fills=int((amounts>0).sum()),volume=int(amounts.sum()))


if __name__ == '__main__':
    rows = []
    for date in (TRAIN[0],TEST[0]):
        for code in SZ:
            day = raw_day(date,code)
            for profile in PROFILES:
                row = compare(day,date,code,*profile)
                rows.append(row)
                print(row,flush=True)
    dump(OUT/'parity.json',rows)
