"""Post-hoc check of original IOC limits against later same-timestamp stock updates."""
import argparse
from decimal import Decimal as D
from pathlib import Path
import json
from types import SimpleNamespace as NS
from zipfile import ZipFile,ZIP_DEFLATED

import polars as pl
from arbbench.panel import ETF
from arbbench.protocol import ROOT,RESULT,record,sha
from backtest_review import opportunity_run as op, nas_check, train_gate, phase_stream as stream
from backtest_review.pilot_input import require
from hft_platform.arb.strategy import InstantArbStrategy,_sweep
from hft_platform.arb import feed

CLOCK = "dirclock_bd777754f50b"
DIGEST = "b1ccd7caf37d937cc3c0938b64e8f80839dedb657283a5187a33478e1757a960"
MS = 1000000


def pack(path):
    op.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/direction_gap.py")


def stock_book(r,c):
    def levels(n):
        return tuple(feed._level(r[p],r[q]) for p,q in zip(stream.DEPTH[n:n+10],stream.DEPTH[n+10:n+20])
                     if (r[p] or 0)>0 and (r[q] or 0)>0)
    ts = r["ts"]
    close = feed._price(r.get("pre_close"))
    down,up = feed._limits(c.symbol,close,c)
    bids,asks = levels(0),levels(20)
    valid = bool(r.get("valid",True) and not r.get("halted") and not (bids and asks and bids[0][0]>=asks[0][0]))
    return feed.QuoteBook(c.symbol,ts,ts+MS,bids,asks,feed._price(r.get("last_price",r.get("price"))),
                close,limit_up=feed._price(r.get("limit_up")) or up,limit_down=feed._price(r.get("limit_down")) or down,
                valid=valid)


def changed_legs(snapshot,now,source,components,actual):
    strat = InstantArbStrategy(exit_mode="residual")
    before,after = {},{}
    for r in snapshot:
        symbol = r["wind_code"]
        if symbol not in components or not feed._continuous(r["ts"]):
            continue
        require(symbol not in after or after[symbol]["ts"]<r["ts"],"duplicate quote")
        after[symbol] = r
        if (r["ts"]+MS,symbol)<=(now,source):
            before[symbol] = r
    changes = []
    expected,observed,mechanical = 0,0,0
    deposit = D(0)
    for sym,c in components.items():
        old = stock_book(before[sym],c)
        new = stock_book(after[sym],c)
        require(old.local_ts<=now and now-old.exch_ts<=strat.stale_ns,"expiry")
        leg = strat._stock(NS(fee_schedule=op.ph.FeeSchedule()),c,old,True)
        require(leg is not None,"missing stock")
        intended = leg.qty
        available = _sweep(new,True,intended,leg.limit)[0] if new.valid else 0
        forecast = c.shares-intended
        expected += forecast
        deposit += leg.deposit
        booked = actual.get(sym,0)
        observed += booked
        mechanical += c.shares-available
        if forecast!=booked or intended!=available:
            changes.append(dict(symbol=sym,planned=intended,forecast=forecast,
                actual=booked,visible_qty=available,limit=leg.limit,old_ask=old.best_ask,
                new_ask=new.best_ask,old_ts=old.exch_ts,new_ts=new.exch_ts,
                same_batch=new.local_ts==now and old.exch_ts<new.exch_ts,
                gap=c.shares-available-booked))
    return dict(changes=changes,expected=expected,observed=observed,mechanical=mechanical,deposit=deposit)


def day_result(base,day,clock,entries,trace):
    hits = [(arm,r) for arm,rows in clock.items() for r in rows if r["side"]=="PREMIUM"]
    if not hits:
        return []
    folder,pcf = op.inputs(base,day)
    comps = {c.symbol:c for c in pcf.components if c.shares and c.substitute_flag.value!="MUST"}
    cols = (*stream.DEPTH,"pre_close","last_price","price","limit_up","limit_down","valid","halted")
    df = stream.frame(folder/"basket_quotes.parquet",cols,["ts","wind_code"])
    rows = []
    for arm,r in hits:
        now = r["ts"]
        opening, = [t for t in entries[arm]["opens"] if t["arb_id"]==r["arb_id"]]
        prior, = [t for t in trace[arm]["trades"] if t["arb_id"]==r["arb_id"]]
        require(now==opening["ts"]==prior["start_ts"] and opening["accepted"],"identity")
        actual = {i["symbol"]:i["shares"] for i in trace[arm]["items"] if i["cr_id"]==prior["cr_id"]
                  and i["kind"]=="CREATE_CASH_SUB"}
        subset = df.filter(pl.col("ts").is_between(now-10000*MS,now+2*MS))
        result = changed_legs(subset.iter_rows(named=True),now,r["source"],comps,actual)
        require(result["expected"]==opening["sub_qty"] and result["observed"]==opening["actual_sub_qty"]
                and result["deposit"]==D(opening["deposit"]),"stock baseline "+day)
        rows.append(dict(arm=arm,arb_id=r["arb_id"],**result))
    return rows


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"dirgap",workspace)
    def load(source,digest):
        p = dest.parent/source/"summary.json"
        require(sha(p)==digest,"receipt")
        return json.loads(p.read_text())
    clock = load(CLOCK,DIGEST)
    archive = load(clock["source"],clock["digest"])
    trace = load(op.REFERENCE,op.REF_SHA)
    days = sum(op.BLOCKS,())
    require(set(days)==set(clock["days"]) and len(days)==32 and all(d[:6] in ("202607","202608") for d in days),"dates")
    record("direction_gap","panel",days,run_id=tag,ref=DIGEST)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    gate = op.ph.verify_gate(workspace/"outputs"/op.ph.SOURCE/"summary.json")
    require(gate["metadata"]==train_gate.metadata(base),"metadata")
    data = {}
    for d in sorted(days):
        data[d] = day_result(base,d,clock["days"][d],archive["days"][d]["arms"],trace["days"][d])
        print(d,len(data[d]),flush=True)
    op.ph.save(dest,"summary",dict(run_id=tag,clock=DIGEST,code=sha(Path(__file__)),days=data))
    (dest/"report.md").write_text("# Post-hoc stock sweep comparison\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"dirgap","direction_gap",pack))
