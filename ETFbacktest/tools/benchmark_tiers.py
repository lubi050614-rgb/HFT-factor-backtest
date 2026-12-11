"""Paired, daily-reset parameter screen for SZSE ETF passive buys."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import pyarrow.parquet as pq

from hft_platform.data import load_day
from hft_platform.engine import Session
from hft_platform.ledger import Portfolio
from hft_platform.runner import audited_events, pick_rule, read
from hft_platform.strategy import BaseStrategy, Cancel, OrderIntent

SECOND = 10**9
# offset from best bid in ticks, capped at one tick below the ask.
LIFETIMES = (0.25, 0.75, 1.5)
GRID = [(offset, ttl) for offset in (-1, 0, 1) for ttl in LIFETIMES]
CASH = 1000000
QTY = 100
LATENCY = 2_000_000


def available_days(root):
    ready, unavailable = [], {}
    for folder in sorted(p for p in root.glob("*/*") if p.is_dir() and len(p.name)==8):
        try:
            for name in ("order","quote","trade"):
                meta = pq.read_metadata(folder/(name+".parquet"))
                if meta.num_rows==0:
                    raise ValueError("empty Parquet")
            ready.append(folder)
        except (OSError, ValueError) as exc:
            unavailable[folder.name] = str(exc)
    return ready, unavailable


class Probe(Session):
    def guard(self):
        super().guard()
        if self.state!="NORMAL":
            self.blocked.append(self.now)

    def sample(self):
        if self.state=="NORMAL" and (self.now-self.start)%(4*SECOND)==5*SECOND//4:
            self.points[self.now] = self.depth


class Quotes(BaseStrategy):
    def __init__(self, prices, ttl):
        self.prices, self.ttl, self.expiry = prices,ttl,0

    def on_timer(self,ctx,ts):
        if ctx.working and ts>=self.expiry:
            return [Cancel(oid) for oid in ctx.working]
        if ts in self.prices and not ctx.working:
            self.expiry = ts+int(self.ttl*SECOND)
            return [OrderIntent("BUY",self.prices[ts],QTY,"GTX")]
        return ()


def rank(scores):
    # Fixed ordering breaks ties; report ties at the truth cutoff separately.
    return sorted(GRID,key=lambda p:(-round(scores[p],8),p))


def day(folder, ymd, symbol, rules, risk):
    t0 = perf_counter()
    day_iso = date.fromisoformat(ymd).isoformat()
    cfg = dict(raw_path_template=str(folder.resolve()),instrument=symbol,exchange="SZSE",feed_latency_ns=1_000_000)
    rule = pick_rule(rules,cfg,day_iso)
    exe = dict(model="historical_fifo",entry_latency_ns=LATENCY,resp_latency_ns=LATENCY,equity_grid_ns=SECOND//4)
    events,stats = load_day(cfg,folder,day_iso,fifo=True)
    audit = stats.pop("_fifo")
    history = audit[0]
    events = audited_events(events,audit)
    probe = Probe(events,Portfolio(CASH),BaseStrategy(),rule,exe,risk)
    probe.points,probe.blocked = {},[]
    probe.run()
    # Choose using locally known state. Later halts truncate a live order.
    blocked = sorted(probe.blocked)
    points = {}
    for t,d in probe.points.items():
        end = t+int(max(LIFETIMES)*SECOND)+2*LATENCY
        if end<=probe.end:
            points[t] = d
    times = sorted(points)
    if not times:
        raise ValueError(f"{ymd}: no comparable windows")
    tick = rule["tick"]
    prices = {offset: {t:round(min(points[t][0][0][0]+offset*tick,points[t][1][0][0]-tick),3)
                       for t in times} for offset in (-1,0,1)}
    common_s = perf_counter()-t0
    robust,fast,cost,robust_qty,fast_qty = {},{},{},{},{}
    for offset,ttl in GRID:
        start = perf_counter()
        p = Portfolio(CASH)
        s = Session(events,p,Quotes(prices[offset],ttl),rule,exe,risk,history=history)
        s.run()
        orders_sent = sum(r["status"]=="PENDING_NEW" for r in s.history)
        if orders_sent!=len(times):
            raise ValueError(f"{ymd}: unmatched decision universe: {orders_sent}/{len(times)}")
        robust[offset,ttl] = float(p.equity(s.mark,rule))-CASH
        robust_qty[offset,ttl] = p.position
        cost[offset,ttl] = perf_counter()-start
    start = perf_counter()
    valid = False
    sells,quote_rows = [],[]
    for e in events:
        if e.invalid:
            valid = False
            quote_rows.append((e.exch,0))
        elif e.kind=="quote":
            valid = True
            quote_rows.append((e.exch,e.value[1][0][0]))
        elif valid and e.kind=="trade" and e.value[0]=="S":
            sells.append((e.exch,e.value[1]))
    stamps = [t for t,_ in sells]
    trade_px = np.array([px for _,px in sells])
    quote_times = [t for t,_ in quote_rows]
    # Same-timestamp market events precede order arrival and cancellation.
    arrival_ask = np.array([quote_rows[bisect_right(quote_times,t+LATENCY)-1][1] for t in times])
    fee_model = Portfolio(CASH)
    for ttl in LIFETIMES:
        minima = []
        for t in times:
            lo = bisect_right(stamps,t+LATENCY)
            j = bisect_right(blocked,t)
            cancel = min(t+int(ttl*SECOND),blocked[j]) if j<len(blocked) else t+int(ttl*SECOND)
            hi = bisect_right(stamps,cancel+LATENCY)
            minima.append(trade_px[lo:hi].min() if hi>lo else np.inf)
        for offset in (-1,0,1):
            px = np.array([prices[offset][t] for t in times])
            fills = px[(px<arrival_ask) & (np.array(minima)<=px)]
            for_fee = OrderIntent("BUY",1.,QTY,"GTX")
            fees = {v:float(fee_model.fee(rule,for_fee,dec_amount(v),0)[1]) for v in set(fills)}
            fast[offset,ttl] = sum((s.mark-v)*QTY-fees[v] for v in fills)
            fast_qty[offset,ttl] = len(fills)*QTY
    return dict(date=day_iso,windows=len(times),data_hash=stats["data_hash"],audit=stats["fifo_audit"]["eligible_ns"],
                mark=s.mark,common_s=common_s,fast_s=perf_counter()-start,rows=[
        dict(offset=o,ttl=t,robust=round(robust[o,t],8),fast=round(fast[o,t],8),robust_qty=robust_qty[o,t],
             fast_qty=fast_qty[o,t],robust_s=cost[o,t]) for o,t in GRID])


def dec_amount(px):
    from decimal import Decimal
    return Decimal(str(px))*QTY


def summarize(days):
    rs,fs,cs = defaultdict(float),defaultdict(float),defaultdict(float)
    for d in days:
        for r in d["rows"]:
            k = r["offset"],r["ttl"]
            rs[k]+=r["robust"]
            fs[k]+=r["fast"]
            cs[k]+=r["robust_s"]
    truth,screen = rank(rs),rank(fs)
    top = truth[:3]
    common = sum(d["common_s"] for d in days)
    baseline = common+sum(cs.values())
    quick = sum(d["fast_s"] for d in days)
    cutoffs = []
    for n in (3,5,7):
        missed = [p for p in top if p not in screen[:n]]
        elapsed = common+quick+sum(cs[p] for p in screen[:n])
        superior = [p for p in truth if round(rs[p],8)>=round(rs[top[-1]],8)]
        cutoffs.append(dict(retained=n,missed=missed,recall=(3-len(missed))/3,
                            tie_inclusive_good=len(superior),tie_inclusive_missed=[p for p in superior if p not in screen[:n]],
                            pipeline_s=elapsed,saved_s=baseline-elapsed,speedup=baseline/elapsed))
    return dict(ranking=[dict(parameter=p,net=round(rs[p],6),fast_net=round(fs[p],6),fast_rank=screen.index(p)+1)
                         for p in truth], ties_at_third=[p for p in truth if round(rs[p],8)==round(rs[top[-1]],8)],
                full_s=baseline,common_s=common,fast_s=quick,cutoffs=cutoffs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("2026"))
    parser.add_argument("--days",type=int,default=6)
    parser.add_argument("--legacy-day",type=Path,help="explicit single-day 20250611 pilot")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--wait-minutes",type=float,default=0,
                        help="wait up to this long for at least two complete trading days")
    args=parser.parse_args()
    if args.days<=0:
        parser.error("--days must be positive")
    if args.legacy_day:
        selected,missing=[(args.legacy_day,"20250611")],{}
    else:
        deadline=perf_counter()+60*args.wait_minutes
        while True:
            ready,missing=available_days(args.root)
            print(f"Complete trading days: {len(ready)}; unavailable: {len(missing)}",flush=True)
            remaining=deadline-perf_counter()
            if len(ready)>=2 or remaining<=0:
                break
            sleep(min(60,remaining))
        if len(ready)<2:
            raise SystemExit(f"Only {len(ready)} complete days; {len(missing)} unavailable. Need at least two.")
        indices=np.linspace(0,len(ready)-1,min(args.days,len(ready)),dtype=int)
        selected=[(ready[i],ready[i].name) for i in indices]
    rules=read(Path("configs/rules/instruments.yaml"))
    risk=read(Path("configs/risk/default.yaml"))
    days=[day(p,d,"159915.SZ",rules,risk) for p,d in selected]
    args.output.write_text(json.dumps(dict(days=days,unavailable_dates=list(missing),**summarize(days)),
                                      indent=2),encoding="utf8")
    print(args.output.resolve())


if __name__=="__main__":
    main()
