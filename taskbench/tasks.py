"""Isolated sell tasks. Prices in Wind units until cash calculation."""
import json
from decimal import Decimal as D
from time import perf_counter
import numpy as np
import polars as pl
from hft_platform import fast_engine as fe
from hft_platform.data import ORDER, TRADE
from microbench.execution import walk, midnight, probes, raw_day, NS, markouts
from microbench.factors import features
from microbench.protocol import SZ, CACHE, TRAIN, TEST, OUT
from arbbench.protocol import ROOT, WORK, DAYS, REF, guard, record, dump, sample, validate, sha

RESULT = ROOT/'taskbench'/'results'
STORE = CACHE/'taskbench'
MS = 10**6
FEED, RESPONSE, HORIZON = MS, 2*MS, 6*NS
RATE = 0.00006
# Entry and cancel latency in ms, resting window in seconds, requested shares.
MAIN = (2, 1, 10000)
PROFILES = (MAIN, (2,5,10000), (19,1,10000))
CAPACITY = (2,1,1000000)


def local_features(day, visible):
    """Only feed states published at or before the local information cutoff."""
    idx = np.flatnonzero(day.feed_flags)
    times = day.ts[idx]
    flags = day.feed_flags[idx]
    def book_at(t):
        ix = np.searchsorted(times,t,side='right') - 1
        keys = flags[np.maximum(0,ix)]
        b = day.feed_fields[np.maximum(0,keys-1)].astype(float)
        session = (t//NS + 8*3600)%86400
        b[(ix<0)|(keys<1)|~(((session>=34200)&(session<41400))|
                              ((session>=46800)&(session<53820)))] = np.nan
        return b
    b = book_at(visible)
    def imb(q):
        return (q[:,2]-q[:,3])/(q[:,2]+q[:,3])
    out = dict(l3_imb=imb(b), l3_wdi=(b[:,4]-b[:,5])/(b[:,4]+b[:,5]),
               l3_spread_ticks=(b[:,1]-b[:,0])/10, l3_bid_qty=b[:,2], l3_ask_qty=b[:,3])
    for ms in (100, 1000):
        old = book_at(visible-ms*MS)
        out[f'l3_imb_delta_{ms}ms'] = imb(b)-imb(old)
        out[f'l3_mid_ticks_{ms}ms'] = (b[:,0]+b[:,1]-old[:,0]-old[:,1])/20
    return b, out


def sweep(book, floor, qty):
    px, depth = book[:,:,0], book[:,:,1]
    size = np.where(px>=floor[:,None],depth,0)
    executed = np.minimum(size,np.maximum(0,qty[:,None]-size.cumsum(axis=1)+size))
    return executed.sum(axis=1),(px*executed).sum(axis=1)


def economics(q, rev, size, mark, ref):
    if np.any((q<0)|(q>size)):
        raise ArithmeticError('sell quantity')
    rem = size-q
    fees = rev/10000*RATE
    # Keep terminal inventory separate. Marked shares have not incurred a transaction fee.
    pnl = rev/10000-fees + np.where(rem, rem*mark, 0.) - size*ref
    return rem, fees, pnl


def schedule(now, entry, ttl):
    if entry<=0 or ttl<=0 or ttl+2*entry+2*RESPONSE>=HORIZON or np.any(np.diff(now)<=HORIZON):
        raise ValueError('invalid or overlapping sell windows')
    arrival = now+entry
    cancel = now+ttl+entry
    return np.column_stack((arrival,arrival+RESPONSE+entry,cancel+RESPONSE+entry,now+HORIZON))


def labels(day, now, limits, profile, task_ids):
    latency, seconds, size = profile
    entry, ttl = latency*MS, seconds*NS
    stamps = schedule(now,entry,ttl)
    query = stamps.ravel()
    enter = np.full(len(query),-1,np.int64)
    enter[::4] = np.arange(len(now))
    book,filled,ahead,first,parts = walk(day,query,enter,limits,size,ttl)
    # Unmodified exchange book. Immediate IOC and delayed IOC never consume one another's depth.
    n = len(now)
    i = np.arange(n)
    target = np.full(n,size,np.int64)
    maker = filled[:,1]
    bid,ask = limits.T
    floor = bid-20
    initial = book[::4,0]
    valid = initial[:,0,0]>0
    cross = valid & (ask<=initial[:,0,0])
    if not np.array_equal(ahead[:,1]<0,cross|~valid):
        raise ArithmeticError('GTX classification')
    reject = cross|~valid
    arrival = stamps[:,0]
    last = np.zeros_like(now)
    in_flight = np.zeros_like(now)
    cuts = []
    for j,s,t,q in parts:
        if s!=1:
            continue
        if t<=arrival[j] or t>arrival[j]+ttl:
            raise ArithmeticError('fill outside working window')
        last[j] = t
        if t>now[j]+ttl:
            in_flight[j] += q
        cuts.append((task_ids[j],t,t+RESPONSE,q,int(ask[j])))
    terminal = np.where(reject,arrival,np.where(maker==size,last,arrival+ttl))+RESPONSE
    fallback = np.where(reject,1,2)
    if np.any((maker<size)&(stamps[i,fallback]!=terminal+entry)):
        raise ArithmeticError('early fallback')
    q0,v0 = sweep(initial,floor,target)
    q1,v1 = sweep(book[i*4+fallback,0],floor,target-maker)
    # Same delayed IOC time as an unfilled non-rejected GTX, with no passive order.
    qw,vw = sweep(book[2::4,0],floor,target)
    q = maker+q1
    v = maker*ask+v1
    end = book[3::4,:,0,0]
    mark = np.where(end.min(axis=1)>0,end.mean(axis=1)/10000,np.nan)
    ref = (bid+ask)/20000
    rem0,fee0,net0 = economics(q0,v0,size,mark,ref)
    rem,fee,net = economics(q,v,size,mark,ref)
    remw,_,netw = economics(qw,vw,size,mark,ref)
    mo = markouts(day,parts,limits,filled)
    gain = net-net0
    r = dict(task_id=task_ids,entry_ms=latency,ttl_s=seconds,target_qty=size,decision_ns=now,
             arrival_ns=arrival,deadline_ns=now+HORIZON,ref_px=ref,limit_raw=floor,ask_raw=ask,
             arrival_valid=valid,gtx_cross=cross,ahead_qty=ahead[:,1],maker_qty=maker,
             first_fill_ns=first[:,1],last_fill_ns=last,cancel_inflight_qty=in_flight,
             cancel_request_ns=np.where(~reject&((maker<size)|(last+RESPONSE>now+ttl)),now+ttl,0),
             cancel_effective_ns=np.where(~reject&(maker<size),arrival+ttl,0),
             terminal_report_ns=terminal,fallback_arrival_ns=np.where(maker<size,terminal+entry,0),
             fallback_qty=q1,fallback_value_raw=v1,base_qty=q0,base_value_raw=v0,base_fee=fee0,
             policy_qty=q,policy_value_raw=v,policy_fee=fee,base_left=rem0,policy_left=rem,
             wait_left=remw,wait_value_raw=vw,wait_delta_bp=(netw-net0)*10000/(size*ref),
             passive_vs_wait_bp=(net-netw)*10000/(size*ref),
             end_mid=mark,base_cost=-net0,policy_cost=-net,delta_cny=gain,
             delta_bp=gain*10000/(size*ref),marked=(rem0+rem)>0,
             **{k:a[:,1] for k,a in mo.items()})
    trace = pl.DataFrame(cuts,schema={'task_id':pl.String,'fill_ns':pl.Int64,'report_ns':pl.Int64,
                                    'qty':pl.Int64,'price_raw':pl.Int64},orient='row')
    return pl.DataFrame(r).fill_nan(None),trace.with_columns(entry_ms=pl.lit(latency),
                                                            ttl_s=pl.lit(seconds),target_qty=pl.lit(size))


def day_tasks(date,code):
    guard('legacy',[date])
    df = features(date,code)
    if df['date'].cast(pl.String).str.replace_all('-','').unique().to_list()!=[date]:
        raise ValueError('panel date')
    ids = probes(df)
    ms = df['ts_ms'].to_numpy()[ids].astype(np.int64)
    day = raw_day(date,code)
    check_day(day,date)
    visible = midnight(date)+ms*MS
    b, x = local_features(day,visible)
    keep = np.isfinite(b[:,0]) & (b[:,0]>20)
    tasks = [f'{date}-{code}-{t}' for t in ms[keep]]
    pre = pl.DataFrame(dict(task_id=tasks,ts_ms=ms[keep],visible_exch_ns=visible[keep],
                            **{k:a[keep] for k,a in x.items()})).fill_nan(None)
    folder = STORE/date/code
    folder.mkdir(parents=True,exist_ok=True)
    pre.write_parquet(folder/'features.parquet')
    profiles = PROFILES+((CAPACITY,) if code=='159915' else ())
    cases = [labels(day,visible[keep]+FEED,b[keep,:2].astype(np.int64),p,tasks) for p in profiles]
    for k,name in enumerate(('pairs','slices')):
        pl.concat([c[k] for c in cases]).write_parquet(folder/(name+'.parquet'))
    return dict(date=date,code=code,scheduled=len(ms),valid=len(tasks),profiles=len(cases),
                scores=sha(CACHE/'scores'/f'{date}_{code}.parquet'),
                supplement=sha(CACHE/'supplement'/f'{date}_{code}.parquet') if code=='159845' else None,
                hashes={name:sha(folder/(name+'.parquet')) for name in ('features','pairs','slices')})


def check_day(day,date):
    start = midnight(date)
    if len(day.ts)==0 or day.ts.min()<start or day.ts.max()>=start+86400*NS or np.any(np.diff(day.ts)<0):
        raise ValueError('wrong tape')


def creations():
    record('sell_confirmations','basket',[REF])
    sym = '159915.SZ'
    meta = validate(sym)
    logs = json.loads((WORK/'grid/base/p1_d1.json').read_text(encoding='utf8'))
    if meta!=json.loads((ROOT/'arbbench/results/159915.SZ_original_inputs.json').read_text(encoding='utf8'))['data']:
        raise ValueError('sample drift')
    tables = []
    for name,cols in [('order',ORDER),('trade',TRADE)]:
        d = pl.read_parquet(sample(sym)/f'etf_{name}.parquet').select(pl.col('ts').dt.timestamp('ns'),*cols)
        tables.append({c:d[c].to_numpy() for c in d.columns})
    day = fe._encode(*tables,np.empty((0,2),np.int64))
    check_day(day,REF)
    events = [a for a in logs['cr_events'] if a['direction']=='CREATE' and a['status']=='ACCEPTED']
    now = np.array([a['ts'] for a in events])
    keys = [a['tag'].split(':')[0] for a in events]
    book,_ = local_features(day,now-FEED)
    if not np.isfinite(book).all() or any(a['etf_shares']!=CAPACITY[-1] for a in events):
        raise ValueError('invalid creation')
    rows = []
    for ttl in (1,5):
        pair,_ = labels(day,now,book[:,:2].astype(np.int64),(2,ttl,CAPACITY[-1]),keys)
        for r in pair.iter_rows(named=True):
            tag = r['task_id']+':ETF_SELL'
            fills = [f for f in logs['trades'] if f['tag']==tag]
            orders = [o for o in logs['orders'] if o['tag']==tag and o['status']=='PENDING_NEW']
            if (len(orders)!=1 or D(orders[0]['price'])*10000!=r['limit_raw']
                or orders[0]['arrival_ts']!=r['arrival_ns']
                or sum(t['qty'] for t in fills)!=r['base_qty']
                or sum(D(t['value']) for t in fills)*10000!=r['base_value_raw']
                or abs(float(sum(D(t['fee']) for t in fills))-r['base_fee'])>1e-7):
                raise ArithmeticError(('original sell mismatch',tag))
        rows.append(pair)
    pl.concat(rows).write_csv(RESULT/'creations.csv')
    print('verified original IOC tasks',len(keys),flush=True)


def build():
    record('sell_tasks','legacy',DAYS,profiles=PROFILES,capacity=CAPACITY)
    RESULT.mkdir(exist_ok=True,parents=True)
    STORE.mkdir(exist_ok=True,parents=True)
    manifest = json.loads((OUT/'inputs.json').read_text(encoding='utf8'))
    data = []
    for date in DAYS:
        guard('legacy',[date])
        panel = CACHE/'features/parquet'/('dt='+date)/'factors.parquet'
        if sha(panel)!=manifest[date]['panel_sha256']:
            raise ValueError('panel drift')
        start = perf_counter()
        for code in SZ:
            data.append(day_tasks(date,code))
        print(date,round(perf_counter()-start,2),'s',flush=True)
    dump(RESULT/'inputs.json',data)
    creations()


if __name__=='__main__':
    build()
