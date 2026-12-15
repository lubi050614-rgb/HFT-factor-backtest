"""Verify sell and fallback decisions against the unchanged fast strategy event loop."""
import numpy as np
import polars as pl
from numba import njit
from hft_platform import fast_engine as fe
from .tasks import (STORE,RESULT,MS,FEED,RESPONSE,raw_day,record,DAYS,SZ,MAIN,guard)


@njit(cache=True)
def execute(ev,now,pos,cash,bid,ask,qb,qa,lb,la,ts,tp,tq,oid,os,st,rq,rp,
            ids,sides,prices,rem,n,state,params,cmds):
    # params rows: decision_ms, price floor, GTX price or 0. One task at a time.
    # state rows: submitted, maker qty, maker value, IOC qty, IOC value, first maker ms, cancel ack ms
    m = int(params[0])
    clock = now//MS
    if ev==fe.EV_TIMER:
        i = int(state[0])
        while i<m and params[3+3*i]<clock:
            i+=1
        state[0]=i
        if i<m and params[3+3*i]==clock:
            if n:
                raise ValueError('overlap')
            maker = int(params[5+3*i])
            state[0] = i+1
            state[1] = i
            state[2] = int(maker>0)
            state[3+i*7] = 1
            cmds[0] = (fe.CMD_NEW,fe.SIDE_SELL,maker or int(params[4+3*i]),int(params[1]),
                       fe.TIF_GTX if maker else fe.TIF_IOC)
            return 1
        j = int(state[1])
        if n and state[2] and clock>=params[3+3*j]+params[2]:
            cmds[0] = (fe.CMD_CANCEL,0,0,ids[0],0)
            return 1
    elif ev==fe.EV_ORDER:
        j = int(state[1])
        base = 3+7*j
        if st==fe.STATUS_FILL:
            a = base+(1 if state[2] else 3)
            if state[2] and not state[a]:
                state[base+5] = clock
            state[a] += rq
            state[a+1] += rq*rp
        elif state[2] and (st==fe.STATUS_CANCELLED or st==fe.STATUS_REJECT):
            state[2] = 0
            state[base+6] = clock
            cmds[0] = (fe.CMD_NEW,fe.SIDE_SELL,int(params[4+3*j]),rq,fe.TIF_IOC)
            return 1
    return 0


def run_engine(day,pairs,action):
    n = len(pairs)
    decision = pairs['decision_ns'].to_numpy()
    if np.any(decision%MS) or len(action)!=n:
        raise ValueError('unaligned')
    qty = pairs['target_qty'][0]
    mat = np.column_stack([decision//MS,pairs['limit_raw'].to_numpy(),
                           pairs['ask_raw'].to_numpy()*action])
    params = np.r_[n,qty,pairs['ttl_s'][0]*1000,mat.ravel()]
    # Sell-all residual, including odd lots after a partial fill. Independent tasks have fresh inventory.
    res = fe.run_fast_strategy(day,execute,params,np.zeros(3+n*7),aligned_timer=True,lot=1,
        feed_latency_ns=FEED,base_inventory=n*qty,initial_cash=100000000,
        risk=dict(stale_ns=600*10**9,depth_crit_ratio=0.,spread_warn_ticks=1000,
                  spread_burst_ticks=1000,cooldown_ns=0,max_position=2*n*qty),
        execution=dict(equity_grid_ns=MS,entry_latency_ns=pairs['entry_ms'][0]*MS,resp_latency_ns=RESPONSE))
    state = res['state'][3:].reshape(-1,7).astype(np.int64)
    if state[:,[1,3]].sum()!=sum(t['qty'] for t in res['trades']):
        raise ArithmeticError('state mismatch')
    return state


def diff(day,pairs,maker):
    z = run_engine(day,pairs,np.full(len(pairs),int(maker)))
    def col(k):
        return pairs[k].to_numpy()
    first = col('first_fill_ns')
    expected = (np.column_stack([col('maker_qty'),col('maker_qty')*col('ask_raw'),
                    col('fallback_qty'),col('fallback_value_raw'),
                    np.where(first>0,(first+RESPONSE)//MS,0),
                    np.where(col('fallback_arrival_ns')>0,col('terminal_report_ns')//MS,0)])
                if maker else np.column_stack([np.zeros((len(z),2),int),col('base_qty'),
                    col('base_value_raw'),np.zeros((len(z),2),int)]))
    bad = np.flatnonzero((z[:,0]>0)&np.any(z[:,1:]!=expected,axis=1))
    return int(z[:,0].sum()),bad,z,expected


def check():
    date = DAYS[0]
    record('sell_engine_check','legacy',[date])
    rows = []
    for code in SZ:
        guard('legacy',[date])
        day = raw_day(date,code)
        p = pl.read_parquet(STORE/date/code/'pairs.parquet').filter(
              (pl.col('entry_ms')==MAIN[0])&(pl.col('ttl_s')==MAIN[1])&(pl.col('target_qty')==MAIN[2]))
        for maker in (False,True):
            submitted,bad,z,expected = diff(day,p,maker)
            if not submitted:
                raise ValueError('empty replay')
            # Consecutive tasks may encounter previously consumed historical orders.
            # Re-run each observed discrepancy from a clean book to test isolated labels.
            print(code,maker,submitted,len(bad),flush=True)
            if len(bad)>12:
                for i in bad[:4]:
                    print(i,z[i],expected[i],flush=True)
                raise ArithmeticError('inspect bulk drift')
            for i in bad:
                count,miss,actual,want = diff(day,p.slice(int(i),1),maker)
                if count!=1 or len(miss):
                    raise ArithmeticError((code,i,actual,want))
            rows.append(dict(date=date,code=code,policy='passive' if maker else 'ioc',
                             scheduled=len(p),submitted=submitted,skipped=len(p)-submitted,
                             path_mismatch=len(bad),isolated_retests=len(bad),unexplained=0))
    pl.DataFrame(rows).write_csv(RESULT/'parity.csv')


if __name__=='__main__':
    check()
