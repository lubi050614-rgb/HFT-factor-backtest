"""Independent virtual orders on an immutable historical price/time book."""
from datetime import datetime, timezone, timedelta
import numpy as np
import polars as pl
from numba import njit
from hft_platform import fast_engine as fe
from hft_platform.data import ORDER, TRADE
from .protocol import CACHE, DAYS, SZ, CODES, TTL_MS, PROFILES, HORIZONS, guard
from .factors import features

NS = 1_000_000_000


def raw_day(date, code):
    guard(date)
    if code not in SZ:
        raise ValueError('no Shanghai FIFO')
    tables = []
    for table, cols in [('order',ORDER),('trade',TRADE)]:
        frame = (pl.scan_parquet(CACHE/'selected'/date/(table+'.parquet'))
                 .filter(pl.col('wind_code')==code+'.SZ')
                 .select(pl.col('ts').dt.timestamp('ns'),*cols).collect())
        tables.append({c:frame[c].to_numpy() for c in frame.columns})
    return fe._encode(*tables,np.empty((0,2),np.int64))


def midnight(date):
    return int(datetime.strptime(date,'%Y%m%d').replace(
        tzinfo=timezone(timedelta(hours=8))).timestamp())*NS


@njit(cache=True)
def walk(d, query, enter, limits, size, ttl):
    """Consume complete exchange bursts before arrivals including ties.
    Every probe can join both sides. The next entry follows cancellation.
    Reads of the ladder never change future history.
    """
    b = fe._book(d.n_orders,len(d.unique_prices))
    m = len(limits)
    quotes = np.zeros((len(query),2,10,2),np.int64)
    fills = np.zeros((m,2),np.int64)
    ahead = np.full((m,2),-1,np.int64)
    first = np.zeros((m,2),np.int64)
    # one row per execution slice, indexed by probe and side
    slices = [(0,0,0,0)]
    level = np.zeros(2,np.int64)
    ip = rank = cutoff = 0
    active = expires = -1
    valid = False
    for k,at in enumerate(query):
        while ip<len(d.ts) and d.ts[ip]<=at:
            begin = ip
            ts = d.ts[ip]
            while ip<len(d.ts) and d.ts[ip]==ts:
                i = ip
                ip += 1
                if d.kind[i]==0:
                    rank += 1
                elif (active>=0 and ts<=expires and valid and not b.unpriced[0]
                      and d.trade_code[i]==0 and fe._continuous(ts)):
                    s = 0 if d.bs_flag[i]==1 else 1
                    if ahead[active,s]>=0 and fills[active,s]<size:
                        passive = d.bid_slot[i] if s==0 else d.ask_slot[i]
                        q,_ = fe._allocate_print(b,s,level[s],limits[active,s],cutoff,
                                                 d.price[i],passive,d.volume[i],size-fills[active,s])
                        if q>0:
                            if fills[active,s]==0:
                                first[active,s] = ts
                            slices.append((active,s,ts,q))
                            fills[active,s] += q
                fe._apply(b,d,i,True)
                if b.unpriced[0]:
                    valid = False
            if d.feed_flags[begin]:
                valid = d.feed_flags[begin]>0
        j = enter[k]
        if j>=0:
            if at<=expires:
                raise ValueError('overlapping maker orders')
            active, cutoff, expires = j, rank, at+ttl
        if not valid or b.unpriced[0] or b.best[0]<0 or b.best[1]<=b.best[0]:
            continue
        for s in range(2):
            p = b.best[s]
            n = 0
            while n<10 and 0<=p<len(d.unique_prices):
                if b.depth[s,p]>0:
                    quotes[k,s,n,0] = d.unique_prices[p]
                    quotes[k,s,n,1] = b.depth[s,p]
                    n += 1
                p += 2*s-1
            if j>=0:
                px = limits[j,s]
                if px<=0 or (d.unique_prices[b.best[1-s]]-px)*(1-2*s)<=0:
                    continue  # GTX would cross
                p = np.searchsorted(d.unique_prices,px)
                level[s] = p if p<len(d.unique_prices) and d.unique_prices[p]==px else -1
                ahead[j,s] = b.depth[s,p] if level[s]>=0 else 0
    return quotes, fills, ahead, first, slices[1:]


def vwap(ladder, qty):
    """Price in yuan and amount executable within displayed ten levels."""
    px, depth = ladder[...,0], ladder[...,1]
    requested = np.broadcast_to(qty,px.shape[:-1])
    units = np.minimum(depth,np.maximum(0,requested[...,None]-depth.cumsum(-1)+depth))
    done = units.sum(-1)
    return np.divide((px*units).sum(-1),done*10000.,
                     out=np.full(done.shape,np.nan),where=done>0), done


def markouts(d, slices, limits, fills):
    # Right-continuous post-burst mid; do not forward-fill invalid book states.
    ix = np.flatnonzero(d.feed_flags)
    times = d.ts[ix]
    flags = d.feed_flags[ix]
    mid = d.feed_fields[np.maximum(0,flags-1),:2].mean(axis=1)/10000
    mid[flags<1] = np.nan
    if not slices:
        return {key+str(h):np.full(fills.shape,np.nan) for key in ('mark','move') for h in (1,5,30)}
    i,s,t,q = np.asarray(slices).T
    def midpoint(h):
        target = t+h*NS
        k = np.searchsorted(times,target,side='right')-1
        sec = (target//NS+28800)%86400
        ok = (k>=0)&(target<=times[-1])&((sec<41400)|((sec>=46800)&(sec<53820)))
        return np.where(ok,mid[k],np.nan)
    out = {}
    for h in (1,5,30):
        for key,base in [('mark',limits[i,s]/10000),('move',midpoint(0))]:
            arr = np.zeros(fills.shape)
            np.add.at(arr,(i,s),(1-2*s)*(midpoint(h)/base-1)*1e4*q)
            out[key+str(h)] = np.where(fills>0,arr/np.maximum(fills,1),np.nan)
    return out


def probes(df):
    t = df['ts_ms'].to_numpy()
    # First available actual snapshot, with causal spacing and valid BBO.
    valid = ((df['flags'].to_numpy() & 11)==0)&(df['bid1_px'].to_numpy()>0)
    valid &= df['ask1_px'].to_numpy()>df['bid1_px'].to_numpy()
    ids = []
    for i in np.flatnonzero(valid):
        end = 41400000 if t[i]<46800000 else 53820000
        if t[i]+16000>=end or (ids and t[i]-t[ids[-1]]<15000):
            continue
        ids.append(i)
    return np.asarray(ids,dtype=int)


def replay(date, code, df, ids, day, delay, qty):
    t = df['ts_ms'].to_numpy()[ids]
    limits = np.rint(df.select('bid1_px','ask1_px').to_numpy()[ids]*10000).astype(np.int64)
    arrivals = midnight(date)+(t+delay)*1_000_000
    horizons = np.array([0,*HORIZONS])
    query, inv = np.unique((arrivals[:,None]+horizons*NS).ravel(),return_inverse=True)
    inv = inv.reshape(len(ids),-1)
    entries = np.full(len(query),-1,np.int64)
    entries[inv[:,0]] = np.arange(len(ids))
    book, filled, ahead, first, parts = walk(day,query,entries,limits,qty,TTL_MS*10**6)
    marks = markouts(day,parts,limits,filled)
    out = []
    for s in (0,1):
        price,amount = vwap(book[inv[:,0],1-s],qty)
        row = dict(ts_ms=t,side=1-2*s,delay_ms=delay,size=qty,entry_px=price,
                   entry_qty=amount,limit_px=limits[:,s]/10000,filled=filled[:,s],
                   queue=ahead[:,s],wait_ms=np.where(first[:,s]>0,(first[:,s]-arrivals)/1e6,np.nan))
        row.update({k:v[:,s] for k,v in marks.items()})
        for j,h in enumerate(HORIZONS,1):
            ok = t+delay+1000*h < np.where(t<46800000,41400000,53820000)
            ladder = book[inv[:,j],s]
            for key,vol in [('tk',amount),('mk',filled[:,s])]:
                px,done = vwap(ladder,vol)
                row[key+'_exit'+str(h)] = np.where(ok & (vol==done),px,np.nan)
                row[key+'_done'+str(h)] = np.where(ok,done,-1)
        out.append(pl.DataFrame(row))
    return pl.concat(out)


def build():
    root = CACHE/'execution'
    root.mkdir(parents=True,exist_ok=True)
    for date in DAYS:
        for code in SZ:
            df = features(date,code)
            day = raw_day(date,code)
            ids = probes(df)
            labels = pl.concat([replay(date,code,df,ids,day,*p) for p in PROFILES])
            labels.write_parquet(root/f'{date}_{code}.parquet')
            print(date,code,len(ids),labels['filled'].sum(),flush=True)


if __name__ == '__main__':
    build()
