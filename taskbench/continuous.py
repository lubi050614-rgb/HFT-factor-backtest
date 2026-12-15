"""Continuous single-leg stress replay. Same preassigned sale schedule, ample inventory."""
import polars as pl
import numpy as np
from .parity import run_engine
from .tasks import STORE,RESULT,TEST,SZ,MAIN,CAPACITY,raw_day,guard,record,economics


def run(profile=MAIN):
    record('sell_stateful','legacy',TEST,profile=profile)
    choices = pl.read_parquet(STORE/'sz_actions.parquet')
    out = []
    for d in TEST:
        for c in (SZ if profile==MAIN else ('159915',)):
            guard('legacy',[d])
            p = pl.read_parquet(STORE/d/c/'pairs.parquet').filter(
                (pl.col('entry_ms')==profile[0])&(pl.col('ttl_s')==profile[1])&(pl.col('target_qty')==profile[2]))
            p = p.join(choices,on='task_id',validate='1:1',how='left',maintain_order='left')
            if p['simple'].null_count() or p['selected'].null_count():
                raise ValueError('missing action')
            day = raw_day(d,c)
            responses = {}
            for label in ('ioc','simple','selected'):
                a = np.zeros(len(p),bool) if label=='ioc' else p[label].to_numpy()
                z = run_engine(day,p,a)
                q = z[:,1]+z[:,3]
                v = z[:,2]+z[:,4]
                rem,fee,y = economics(q,v,profile[-1],p['end_mid'].to_numpy(),p['ref_px'].to_numpy())
                responses[label] = (z[:,0]>0,rem,y,a)
            live,left,base,_ = responses['ioc']
            for label in ('simple','selected'):
                sent,rest,net,act = responses[label]
                common = live&sent
                delta = (net-base)*1e4/profile[-1]/p['ref_px'].to_numpy()
                if not np.isfinite(delta[common]).all():
                    raise ArithmeticError('unpriced')
                predicted = act*p['delta_bp'].to_numpy()
                out.append(dict(date=d,code=c,policy=label,scheduled=len(p),ioc_submitted=int(live.sum()),
                    submitted=int(sent.sum()),paired=int(common.sum()),post=int(act[common].sum()),
                    ioc_incomplete=int((common&(left>0)).sum()),incomplete=int((common&(rest>0)).sum()),
                    predicted_bp=predicted[common].mean(),replayed_bp=delta[common].mean(),
                    delta_cny=(net-base)[common].sum(),changed=int((abs(delta-predicted)[common]>1e-7).sum())))
            print(d,c,out[-2]['replayed_bp'],out[-1]['replayed_bp'],flush=True)
    pl.DataFrame(out).write_csv(RESULT/('continuous.csv' if profile==MAIN else 'capacity.csv'))


if __name__=='__main__':
    run()
    run(CAPACITY)
