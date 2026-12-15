"""Submit only the frozen candidates' selected sides, one order per signal."""
import json
import numpy as np
import polars as pl
from numba import njit
from hft_platform import fast_engine as fe
from microbench.execution import midnight,NS
from microbench.protocol import TTL_MS,PROFILES
from .protocol import RESULT,DAYS,record,guard,sha
from .registry import VAL

@njit(cache=True)
def orders(ev,now,pos,cash,bid,ask,qb,qa,lb,la,ts,tp,tq,oid,os,st,rq,rp,
           ids,sides,prices,rem,n,state,params,cmds):
    if ev!=fe.EV_TIMER: return 0
    sec=now//NS
    i=int(state[0])
    while i<int(params[0]) and params[2+3*i]<sec: i+=1
    state[0]=i
    if i<int(params[0]) and params[2+3*i]==sec:
        cmds[0]=(fe.CMD_NEW,int(params[3+3*i]),int(params[4+3*i]),int(params[1]),fe.TIF_GTX)
        state[1+int(state[-1])]=i
        state[-1]+=1
        state[0]=i+1
        return 1
    if i and sec-params[2+3*(i-1)]>=TTL_MS//1000:
        for j in range(n): cmds[j]=(fe.CMD_CANCEL,0,0,ids[j],0)
        return n
    return 0

def compare(day,date,part,delay,size):
    t=midnight(date)+part['ts_ms'].to_numpy()*10**6
    if not len(t) or np.any(t%NS) or np.any(np.diff(t)<15*NS): raise ValueError('invalid schedule')
    px=np.rint(part['limit_px'].to_numpy()*10000).astype(int)
    side=(1-part['side'].to_numpy())//2
    params=np.r_[len(t),size,np.column_stack([t//NS,side,px]).ravel()]
    res=fe.run_fast_strategy(day,orders,params,np.zeros(len(t)+2),aligned_timer=True,
        base_inventory=12_000_000,initial_cash=100_000_000,
        risk=dict(stale_ns=600*NS,depth_crit_ratio=0.,spread_warn_ticks=1000,
                  spread_burst_ticks=1000,cooldown_ns=0,max_position=50_000_000),
        execution=dict(equity_grid_ns=NS,entry_latency_ns=delay*10**6))
    state=res['state']
    used=state[1:1+int(state[-1])].astype(int)
    amount=np.zeros(len(t),int)
    first=np.zeros_like(amount)
    for tr in res['trades']:
        i=used[tr['order_id']-1]
        amount[i]+=tr['qty']
        if not first[i]: first[i]=tr['exchange_ts']
    submitted=np.zeros(len(t),bool)
    submitted[used]=True
    wait=(first-t-delay*10**6)/1e6
    expected=part['filled'].to_numpy()
    mismatch=submitted&((expected!=amount)|((expected>0)&(wait!=part['wait_ms'].to_numpy())))
    return part.select('ts_ms','side','limit_px','queue','filled','wait_ms').with_columns(
        submitted=pl.Series(submitted),engine_qty=pl.Series(amount),
        engine_wait_ms=pl.Series(np.where(amount>0,wait,np.nan)),mismatch=pl.Series(mismatch))

def audit():
    date=DAYS[0]
    record('candidate_fifo','parity',[date],profiles=PROFILES)
    guard('legacy',DAYS)
    from validation.build import NEW,ROOT,CONC,encode
    from validation.evaluate import Rules
    names=[CONC]+pl.read_csv(VAL/'cross_check.csv').filter(pl.col('consistent'))['name'].to_list()
    if len(names)!=5: raise ValueError(names)
    meta=json.loads((VAL/'inputs.json').read_text())[date]
    frozen=json.loads((VAL/'frozen.json').read_text())
    if sha(ROOT/'freeze.npz')!=frozen['reference']: raise ValueError('calibration drift')
    rules=Rules(np.load(ROOT/'freeze.npz'),False)
    folder=ROOT/'selected'/date
    for k in ('order','trade'):
        if sha(folder/(k+'.parquet'))!=meta[k][-1]: raise ValueError('source drift')
    frames=[]
    for code in NEW:
        guard('parity',[date])
        base=ROOT/'blocks'/(date+'_'+code)
        paths=[base/f for f in ('x.parquet','y.parquet')]
        if [sha(p) for p in paths]!=meta[code][1:]: raise ValueError('probe drift')
        x,y=map(pl.read_parquet,paths)
        keys,actions=rules.decisions(x)
        day=encode(folder,code)
        t=x['ts_ms'].to_numpy()
        ok=t+60500<np.where(t<46800000,41400000,53820000)
        for name in names:
            col=CONC if name==CONC else 'single/'+name
            act=actions[:,keys.index(col)]
            selected=pl.DataFrame(dict(ts_ms=x['ts_ms'],side=act.astype('int32'))).filter(
                pl.Series(ok&(act!=0)))
            if not selected.height: raise ValueError('no signals '+code+' '+name)
            for delay,size in PROFILES:
                part=y.filter((pl.col('delay_ms')==delay)&(pl.col('size')==size)).join(
                    selected,on=['ts_ms','side'],validate='1:1').sort('ts_ms')
                if len(part)!=len(selected): raise ValueError('misaligned signals')
                frames.append(compare(day,date,part,delay,size).with_columns(name=pl.lit(name),
                              date=pl.lit(date),code=pl.lit(code),delay=pl.lit(delay),size=pl.lit(size)))
        print('parity',code,flush=True)
    rows=pl.concat(frames)
    rows.write_parquet(RESULT/'candidate_orders.parquet')
    stats=rows.group_by('name','delay','size').agg(pl.len().alias('planned'),
        pl.col('submitted').sum(),(pl.col('engine_qty')>0).sum().alias('filled'),
        (pl.col('submitted')&(pl.col('queue')<0)).sum().alias('invalid_or_cross'),
        pl.col('engine_qty').sum(),pl.col('mismatch').sum()).sort('name','delay','size')
    stats.write_csv(RESULT/'candidate_parity.csv')
    print(stats.select('planned','submitted','filled','mismatch').sum().rows())
    if rows['mismatch'].any() or not stats['submitted'].min(): raise ValueError('order parity')

if __name__=='__main__': audit()
