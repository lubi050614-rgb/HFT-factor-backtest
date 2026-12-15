"""Matched passive probes. Downsample the very same exchange tape every three seconds."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path

from arbbench.grid import write
from arbbench.panel import ETF
from arbbench.protocol import REF, record
from backtest_review.replay_stages import prepare
from hft_platform.arb.feed import _l3_events, _l3_histories, MarketEvent
from hft_platform.arb.matcher import HybridMatcher, LiveOrder

NS = 10**9


def experiment():
    record("paired_fifo", "panel", [REF], cadence_s=3, ttl_s=9)
    root, pcf = prepare(REF)
    history = _l3_histories(root, ETF, {ETF}, pcf.trade_date)[ETF]
    tape = iter(_l3_events(history, ETF, lambda s,t: 0, True, True, [], None))
    models = {"fifo":HybridMatcher(ETF, "l3_fifo"),
              **{k:HybridMatcher(ETF,l2_queue_model=k) for k in ("strict","conservative","optimistic")}}
    e = next(tape)
    amount = count = volume = 0
    mid_ts, mids, orders = [], [], {}
    book = None

    def collect(key, fills):
        for f in fills:
            orders[f.order_id]["fills"][key].append(f)

    def advance(t):
        nonlocal amount, count, volume, book, e
        while e and e.exch_ts <= t:
            collect("fifo", models["fifo"].on_market_exchange(e))
            if e.kind == "l3_raw":
                for kind, row in e.payload.rows:
                    if kind=="trade" and row["trade_code"]=="0":
                        volume += row["volume"]
                        amount += row["price"]*row["volume"]
                        count += 1
            else:
                book = e.payload
                mid_ts.append(e.exch_ts)
                mids.append(book.mid_price if book.valid else 0)
            e = next(tape, None)

    midnight = int(datetime.fromisoformat(pcf.trade_date+"T00:00:00+08:00").timestamp())*NS
    for lo,hi in ((34200,41400),(46800,53820)):
        for sec in range(lo,hi,3):
            t = midnight + sec*NS
            advance(t)
            if book is None or book.exch_ts < midnight+lo*NS:
                continue
            snapshot = replace(book,exch_ts=t,local_ts=t,acc_volume=volume,trade_count=count,
                               acc_amount=D(amount)/10000)
            for name,m in models.items():
                if name!="fifo":
                    collect(name,m.on_market_exchange(MarketEvent(t,t,ETF,"quote",snapshot)))
            if orders:
                last = orders[len(orders)]
                if t < last["expires"] < t+3*NS:
                    advance(last["expires"])
                    for m in models.values():
                        m.on_cancel_arrival(len(orders),last["expires"])
            if sec+16>=hi or (sec-lo)%30!=3 or not snapshot.valid or not snapshot.mid_price:
                continue
            i = (sec-lo)//30
            side = ("BUY","SELL")[i%2]
            qty = (100,10000)[i//2%2]
            age = (3,1500,2999)[i//4%3]
            px = snapshot.best_bid if side=="BUY" else snapshot.best_ask
            ts = t + age*10**6
            advance(ts)
            oid = len(orders)+1
            entry = orders[oid] = dict(ts=ts, side=side, qty=qty, age_ms=age, session="am" if lo==34200 else "pm",
                spread="1tick" if snapshot.best_ask-snapshot.best_bid==D(".001") else "wide",
                status={}, fills=defaultdict(list))
            for name,m in models.items():
                status, fills = m.on_order_arrival(LiveOrder(oid,ETF,True,side,px,qty,tif="GTX"),ts)
                entry["status"][name]=status
                collect(name,fills)
            entry["expires"] = ts+9*NS
    assert all(not m.working for m in models.values())
    out = {}
    for name in models:
        buckets = defaultdict(list)
        for r in orders.values():
            for key in ("all","side","qty","age_ms","session","spread"):
                buckets["all" if key=="all" else f"{key}={r[key]}"].append(r)
        report = out[name] = {}
        for key, group in buckets.items():
            qty = count = full = wait = marked = adverse = rejected = 0
            for r in group:
                fills = r["fills"][name]
                rejected += r["status"][name]=="REJECTED"
                n = sum(f.qty for f in fills)
                assert n<=r["qty"]
                count += n>0
                full += n==r["qty"]
                qty += n
                for f in fills:
                    assert r["ts"]<=f.ts<=r["expires"]
                    wait += (f.ts-r["ts"])*f.qty
                    j = bisect_right(mid_ts,f.ts+5*NS)-1
                    if j>=0 and mids[j]:
                        adverse += (f.price-mids[j])*(1 if r["side"]=="BUY" else -1)*f.qty
                        marked += f.qty
            report[key] = dict(n=len(group),rejected=rejected,positive=count,full=full,
                filled=qty, quantity_rate=qty/sum(r["qty"] for r in group),
                mean_wait_ms=wait/qty/10**6 if qty else None, marked_qty=marked,
                adverse_ticks_5s=float(1000*adverse/marked) if marked else None)
        print(name,report["all"])
    write(Path(__file__).with_name("paired.json"),out)


if __name__ == "__main__":
    experiment()
