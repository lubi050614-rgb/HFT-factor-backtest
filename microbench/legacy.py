"""Reproduce the original expanding head edge at full snapshot frequency."""
import numpy as np
import polars as pl
from numba import njit
from .protocol import CACHE, OUT, TRAIN, TEST, DAYS, SZ
from .factors import features
from .evaluate import ics,average


@njit(cache=True)
def head(x,t,y,h=60,tau=.05):
    # Sorted coordinates only index the count tree. Queries see the prefix including i.
    total = np.zeros((4,x.shape[1]))
    for j in range(x.shape[1]):
        a = x[:,j]
        coord = np.unique(a[np.isfinite(a)])
        counts = np.zeros(len(coord)+1,np.int64)
        last = -1
        clock = np.zeros(2,np.int64)
        for i,v in enumerate(a):
            if not np.isfinite(v):
                continue
            last += 1
            k = np.searchsorted(coord,v)+1
            p = k
            while p<len(counts):
                counts[p] += 1
                p += p & -p
            for side in range(2):
                if t[i]<clock[side]:
                    continue
                # For each tail include ties at the threshold.
                p = k if side==0 else k-1
                n = 0
                while p>0:
                    n += counts[p]
                    p -= p & -p
                if (n>np.ceil((1-tau)*last) if side==0 else n<=np.floor(tau*last)):
                    clock[side] = t[i]+h*1000
                    if np.isfinite(y[i]):
                        total[side,j] += (1-2*side)*y[i]*1e4
                        total[side+2,j] += 1
    return total


def run(mode):
    codes = SZ if mode=='sz' else ['159845'] if mode=='iopv' else ['588000']
    frame = pl.read_csv(OUT/f'{mode}_train.csv')
    names = sorted(frame['name'].unique().to_list())
    records = {}
    for date in DAYS:
        parts = []
        for c in codes:
            df = features(date,c)
            z = pl.read_parquet(CACHE/('supplement' if mode=='iopv' else 'scores')/f'{date}_{c}.parquet',
                                columns=['ts_ms',*names])
            if not df['ts_ms'].equals(z['ts_ms']):
                raise ValueError('legacy misalignment')
            x,t,y = z.drop('ts_ms').to_numpy(),df['ts_ms'].to_numpy(),df['fwd_mid_ret_60s'].to_numpy()
            parts.append((ics(x,y),head(x,t,y)))
        records[date] = (average([i for i,v in parts]),sum(v for i,v in parts))
    phases = {}
    for phase,dates in [('train',TRAIN),('test',TEST)]:
        ic = average([records[d][0] for d in dates])
        if phase=='train':
            direction = np.sign(ic)
        a,b,n,m = sum(records[d][1] for d in dates)
        # Reversing the sign swaps the two inclusive tails.
        long = np.where(direction>0,a,b*-1)/np.maximum(1,np.where(direction>0,n,m))
        short = np.where(direction>0,b,a*-1)/np.maximum(1,np.where(direction>0,m,n))
        ok = np.isfinite(direction)&(direction!=0)&(n>0)&(m>0)
        for key,val in [('long',long-6),('short',short-6),('best',np.maximum(long,short)-6),
                        ('combined',direction*(a+b)/np.maximum(1,n+m)-6)]:
            phases[phase+'_'+key] = np.where(ok,val,np.nan)
        phases[phase+'_ic'] = ic
    pl.DataFrame(dict(name=names,**phases)).fill_nan(None).write_csv(
        OUT/f'{mode}_legacy.csv',float_precision=7)


if __name__=='__main__':
    for mode in ('iopv','sh','sz'):
        run(mode)
