"""Timed, non-overlapping actions in the original stateful Numba strategy engine."""
import numpy as np
import polars as pl
from numba import njit
from hft_platform import fast_engine as fe
from .execution import raw_day, midnight, NS, probes
from .protocol import OUT, CACHE, SZ, TEST, TRAIN, FEE, SEED, dump
from .factors import features

BASE = 50000


@njit(cache=True)
def timed(ev,now,pos,cash,bid,ask,qb,qa,lb,la,ts,tp,tq,oid,os,st,rq,rp,
          ids,sides,prices,rem,n,state,params,cmds):
    if ev!=fe.EV_TIMER:
        return 0
    sec = now//1_000_000_000
    i = int(state[0])
    while i<len(params) and params[i]<sec:
        i += 4
    state[0] = i
    if i==len(params) or params[i]!=sec:
        return 0
    state[0] += 4
    action,side,px = int(params[i+1]),int(params[i+2]),int(params[i+3])
    if action==1:
        state[1] += 1
        cmds[0] = (fe.CMD_NEW,side,px,1000,fe.TIF_GTX)
    elif action==2:
        for j in range(n):
            cmds[j] = (fe.CMD_CANCEL,0,0,ids[j],0)
        return n
    else:
        qty = abs(pos-BASE)//100*100
        if not qty:
            return 0
        side = int(pos>BASE)
        limit = max(10,bid-100) if side else ask+100
        cmds[0] = (fe.CMD_NEW,side,limit,qty,fe.TIF_IOC)
    return 1


def simulate(day, time, direction, prices):
    commands = []
    next_allowed = 0
    for i,d in enumerate(direction):
        t = time[i]
        if not d or t<next_allowed:
            continue
        side = int(d<0)
        commands.extend([[t,1,side,prices[i,side]],[t+5,2,0,0],[t+60,3,0,0]])
        next_allowed = t+75
    result = fe.run_fast_strategy(day,timed,np.asarray(commands).ravel(),np.zeros(2),
        base_inventory=BASE,aligned_timer=True,commission=FEE/1e4,
        execution=dict(entry_latency_ns=50_000_000,equity_grid_ns=NS))
    return dict(planned=len(commands)//3,submitted=int(result['state'][1]),
                turnover=result['turnover'],net=result['net_pnl'],gross=result['gross_pnl'],
                fills=result['fills'],remaining=int(result['ending_position']-BASE))


def champions():
    stats = pl.read_csv(OUT/'sz_train.csv').filter((pl.col('h')==60)&(pl.col('delay')==50)&
        (pl.col('size')==1000)&(pl.col('days')==4)&(pl.col('n')>=500))
    leg = pl.read_csv(OUT/'sz_legacy.csv').select('name','train_best','train_ic')
    stats = stats.join(leg,on='name').with_columns(pl.col('train_ic').abs().alias('absolute_ic'))
    choices = {}
    for key in ['absolute_ic','train_best','maker','maker_gain']:
        best = stats.drop_nulls(key).sort([key,'name'],descending=[True,False]).row(0,named=True)
        choices[key] = (best['name'],int(best['direction']))
    return choices


def run():
    champs = champions()
    dump(OUT/'champions.json',champs)
    rows = []
    for code in SZ:
        def data(date):
            frame = features(date,code)
            ids = probes(frame)
            scores = pl.read_parquet(CACHE/'scores'/f'{date}_{code}.parquet')
            if not scores['ts_ms'].equals(frame['ts_ms']):
                raise ValueError('signal misalignment')
            return frame[ids],scores[ids]
        train = pl.concat([data(d)[1] for d in TRAIN])
        for date in TEST:
            df,score = data(date)
            day = raw_day(date,code)
            t = df['ts_ms'].to_numpy()//1000
            price = np.rint(df.select('bid1_px','ask1_px').to_numpy()*10000).astype(int)
            eligible = (t+61<np.where(t<46800,41400,53820))
            time = midnight(date)//NS+t
            for key,(name,sign) in champs.items():
                lo,hi = np.nanquantile(train[name].to_numpy(),[.05,.95])
                y = score[name].to_numpy()
                signal = np.where(y>hi,sign,np.where(y<lo,-sign,0))
                signal[~np.isfinite(y)|~eligible] = 0
                result = simulate(day,time,signal,price)
                rows.append(dict(date=date,code=code,rule=key,name=name,**result))
                # Paired placebo keeps exactly the same entry times; randomizes side.
                rng = np.random.default_rng(SEED+int(code)+int(date))
                placebo = signal*rng.choice([-1,1],size=len(signal))
                rows.append(dict(date=date,code=code,rule=key+'_random',name=name,
                                 **simulate(day,time,placebo,price)))
            print(date,code,flush=True)
    df = pl.DataFrame(rows)
    df.write_csv(OUT/'strategy.csv')
    print(df.group_by('rule').agg(pl.col('net','turnover','submitted','fills').sum()).rows())


if __name__=='__main__':
    run()
