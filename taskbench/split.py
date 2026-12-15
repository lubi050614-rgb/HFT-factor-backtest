"""159915 sell execution. Fixed price floor, report-gated serial children, no order overlap."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
from .tasks import (fe,MS,NS,FEED,RESPONSE,ROOT,STORE,RESULT,WORK,ORDER,TRADE,
                    DAYS,TEST,TRAIN,REF,record,guard,sha,sample,validate,dump,raw_day,
                    local_features,check_day,economics,RATE)

SIZE = 1_000_000
ENTRY = 2*MS
SYMBOL = '159915'
DIR = RESULT.parent/'split-results'
CACHE = STORE/'split'
POLICIES = ('once','retry','half_wait','half_post','depth_wait','depth_post','gated_post')
# Send offsets in ms. Exchange deliveries precede same-time reports and timers.
STAMPS = (0,4,1000,1004,5900)
STATES = ['sent','first_qty','post_qty','mid_qty','last_qty','value_raw','cancel_requested',
          'rejects','last_report_ms','orders','active','phase','cancel_fills','first_target',
          'post_target','mid_target','last_target']
WIDTH = len(STATES)


def plan(policy,depth,size=SIZE):
    if policy not in POLICIES or size<=0 or size%100:
        raise ValueError('policy or quantity')
    b,a = depth[:,0],depth[:,1]
    if np.any(~np.isfinite(depth)) or np.any(depth<=0):
        raise ValueError('missing local depth')
    half = (size//200)*100
    if policy.startswith('half'):
        qty = np.full(len(b),half)
    elif policy.startswith('depth'):
        qty = np.minimum(size,np.maximum(size//400*100,b//100*100))
    elif policy=='gated_post':
        qty = np.where(b>a,half,size)
    else:
        qty = np.full(len(b),size)
    return qty.astype(np.int64), (qty<size)&policy.endswith('_post')


@njit(cache=True)
def strategy(ev,now,pos,cash,bid,ask,qb,qa,lb,la,ts,tp,tq,oid,os,st,rq,rp,
             ids,sides,prices,rem,n,state,params,cmds):
    if ev!=fe.EV_TIMER and ev!=fe.EV_ORDER:
        return 0
    clock = now//MS
    total = int(params[0])
    target = int(params[1])
    if ev==fe.EV_TIMER:
        i = int(state[0])
        while i<total and int(params[3+5*i])<clock:
            i += 1
        state[0] = i
        if i<total and int(params[3+5*i])==clock:
            if n or (state[1] and state[2+(int(state[1])-1)*WIDTH+10]):
                raise ValueError('live order at next task')
            state[0],state[1] = i+1,i+1
            state[2+i*WIDTH] = 1
    i = int(state[1])-1
    if i<0:
        return 0
    base,k = 2+i*WIDTH,3+i*5
    age = clock-int(params[k])
    if ev==fe.EV_ORDER:
        if st==fe.STATUS_ACCEPT:
            return 0
        phase = int(state[base+11])
        if not state[base+10] or phase<1 or rq<=0:
            raise ValueError('unexpected report')
        if st==fe.STATUS_FILL:
            state[base+phase] += rq
            state[base+5] += rq*rp
            if phase==2 and age>1002:
                state[base+12] += rq
        if st==fe.STATUS_REJECT:
            state[base+7] += 1
        state[base+10] -= rq
        state[base+8] = age
        if state[base+10]<0 or age>6000:
            raise ValueError('invalid order terminal')
        return 0
    if age!=0 and age!=4 and age!=1000 and age!=1004 and age!=5900:
        return 0
    if age==1000:
        if n and state[base+11]==2:
            state[base+6] = 1
            cmds[0]=(fe.CMD_CANCEL,0,0,ids[0],0)
            return 1
        return 0
    if age>0 and not params[2]:
        return 0
    left = target
    for j in range(1,5):
        left -= int(state[base+j])
    if left<=0 or n or state[base+10]:
        return 0
    tif = fe.TIF_IOC
    price = int(params[k+1])
    if age==0:
        phase = 1
        left = int(params[k+3])
    elif age==4:
        if not params[k+4]:
            return 0
        phase = 2
        tif = fe.TIF_GTX
        price = int(params[k+2])
    elif age==1004:
        phase = 3
    else:
        phase = 4
    state[base+9] += 1
    state[base+10],state[base+11] = left,phase
    state[base+12+phase] = left
    cmds[0] = (fe.CMD_NEW,fe.SIDE_SELL,price,left,tif)
    return 1


def replay(day,frame,policy,size=SIZE,switch=None):
    times = frame['decision_ns'].to_numpy()
    if not len(times) or np.any(times%MS) or np.any(np.diff(times)<=6*NS):
        raise ValueError('invalid schedule')
    first,post = plan(policy,frame.select('bid_qty','ask_qty').to_numpy(),size)
    if switch is not None:
        if policy!='half_post' or len(switch)!=len(frame) or switch.dtype!=bool:
            raise ValueError('invalid routing')
        first = np.where(switch,first,size)
        post = post&switch
    mat = np.column_stack((times//MS,frame['limit_raw'],frame['ask_raw'],first,post))
    n = len(times)
    params = np.r_[n,size,int(policy!='once'),mat.ravel()]
    res = fe.run_fast_strategy(day,strategy,params,np.zeros(2+n*WIDTH),aligned_timer=True,lot=1,
        feed_latency_ns=FEED,base_inventory=n*size,initial_cash=100000000,commission=RATE,
        risk=dict(stale_ns=600*NS,depth_crit_ratio=0.,spread_warn_ticks=1000,
                  spread_burst_ticks=1000,cooldown_ns=0,max_position=2*n*size),
        execution=dict(equity_grid_ns=MS,entry_latency_ns=ENTRY,resp_latency_ns=RESPONSE))
    z = res['state'][2:].reshape(-1,WIDTH).astype(np.int64)
    q = z[:,1:5].sum(axis=1)
    if np.any(z[:,10]) or np.any(q>size) or n*size-res['ending_position']!=q.sum():
        raise ArithmeticError('position or terminal mismatch')
    if np.any(z[:,1:5]>z[:,13:17]):
        raise ArithmeticError('overfilled child')
    # Match each report to the parent by exchange clock; verify individual historical orders.
    fills = res['trades']
    volume = np.zeros(n,np.int64)
    value = np.zeros(n,np.int64)
    at = np.searchsorted(times,[t['exchange_ts'] for t in fills],side='right')-1
    used = Counter()
    floor = frame['limit_raw'].to_numpy()
    for j,t in zip(at,fills):
        price = round(t['price']*10000)
        if j<0 or t['exchange_ts']-times[j]>6*NS or price<floor[j] or t['side']!='SELL':
            raise ArithmeticError('fill outside price or time limit')
        volume[j] += t['qty']
        value[j] += t['qty']*price
        if t['source_trade_id']==-1:
            used[t['source_order_id']] += t['qty']
    if not np.array_equal(q,volume) or not np.array_equal(z[:,5],value):
        raise ArithmeticError('execution mismatch')
    if abs(sum(t['fee'] for t in fills)-value.sum()*RATE/10000)>1e-5:
        raise ArithmeticError('fee mismatch')
    if used:
        idx = day.kind==0
        ids = day.orig_id[idx]
        order = np.argsort(ids)
        keys = np.array(list(used))
        slots = order[np.searchsorted(ids[order],keys)]
        if np.any(ids[slots]!=keys) or np.any(day.volume[idx][slots]<np.array(list(used.values()))):
            raise ArithmeticError('reused historical liquidity')
    return pl.DataFrame(z,schema=STATES,orient='row')


def load(date):
    if date==REF:
        meta = validate(SYMBOL+'.SZ')
        if meta!=json.loads((ROOT/'arbbench/results/159915.SZ_original_inputs.json').read_text())['data']:
            raise ValueError('reference source drift')
        tables = []
        for name,cols in [('order',ORDER),('trade',TRADE)]:
            df = pl.read_parquet(sample(SYMBOL+'.SZ')/f'etf_{name}.parquet').select(
                pl.col('ts').dt.timestamp('ns'),*cols)
            tables.append({c:df[c].to_numpy() for c in df.columns})
        day = fe._encode(*tables,np.empty((0,2),np.int64))
        p = pl.read_csv(RESULT/'creations.csv').filter(pl.col('ttl_s')==1)
    else:
        guard('legacy',[date])
        path = STORE/date/SYMBOL/'pairs.parquet'
        item = next(m for m in json.loads((RESULT/'inputs.json').read_text())
                    if m['date']==date and m['code']==SYMBOL)
        if sha(path)!=item['hashes']['pairs']:
            raise ValueError('task drift')
        day = raw_day(date,SYMBOL)
        p = pl.read_parquet(path).filter((pl.col('target_qty')==SIZE)&(pl.col('ttl_s')==1)&
                                        (pl.col('entry_ms')==2))
    check_day(day,date)
    now = p['decision_ns'].to_numpy()
    b,_ = local_features(day,now-FEED)
    if not np.isfinite(b).all() or np.any(b[:,0]-20!=p['limit_raw'].to_numpy()) or np.any(
            b[:,1]!=p['ask_raw'].to_numpy()):
        raise ValueError('decision book changed')
    frame = p.select('task_id','decision_ns','ref_px','end_mid','limit_raw','ask_raw',
                     'base_qty','base_value_raw').with_columns(
                        bid_qty=pl.Series(b[:,2].astype(int)),ask_qty=pl.Series(b[:,3].astype(int)))
    if not np.isfinite(frame['end_mid'].to_numpy()).all():
        raise ValueError('unpriced deadline')
    return day,frame


def run(date):
    record('split_sell','basket' if date==REF else 'legacy',[date],policies=POLICIES)
    DIR.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    day,full = load(date)
    print(date,len(full),'loaded',flush=True)
    scopes = [('creation',full)] if date==REF else [('dense',full),('sparse',full[::8])]
    for scope,frame in scopes:
        out = []
        for policy in POLICIES:
            z = replay(day,frame,policy)
            out.append(pl.concat([frame,z],how='horizontal').with_columns(
                 policy=pl.lit(policy),date=pl.lit(date),scope=pl.lit(scope)))
            print(date,scope,policy,z['sent'].sum(),flush=True)
        pl.concat(out).write_parquet(CACHE/f'{date}_{scope}.parquet')


if __name__=='__main__':
    import sys
    for date in sys.argv[1:] or (REF,*DAYS):
        run(date)
