"""Frozen July/August round outcomes. No model or policy changes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
from decimal import Decimal as D
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import ROOT, RESULT, record, sha
from arbbench.panel import ETF, CAL
from backtest_review import opportunity_run as op, phase_run as ph, nas_check, train_gate
from backtest_review.pilot_input import require

PROTOCOL = "research-plan/DIRECTION_PROTOCOL.md"
SOURCE = "opps_dee32a0b7a67"
EXPECTED = "2912cef8cd9fbe5ed3aa06b85a0dac6472fb125ab2b40270c33ead979e8f955a"
HORIZONS = (1,5,30,60,300)
SEC = 10**9


def pack(path):
    op.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/direction_run.py")
        z.write(ROOT/PROTOCOL,PROTOCOL)


def sales(start, end, delivered, prices, fills):
    """Actual reported sells joined by round and symbol, in receipt order."""
    left = delivered.copy()
    require(left and all(q>0 and prices[k]>0 for k,q in left.items()),"bad delivery")
    def point():
        return dict(qty=sum(left.values()),value=sum((q*prices[k] for k,q in left.items()),D(0)))
    result = dict(receipt=start, initial=point(), completed_ns=None)
    clock = (start+28800*SEC)%(86400*SEC)
    limit = (41400 if clock<41400*SEC else 53820)*SEC
    last = start
    pos = 0
    for h in (*HORIZONS,None):
        until = start+h*SEC if h else end
        if h and (until>end or clock+h*SEC>=limit):
            result[str(h)] = None
            continue
        while pos<len(fills) and fills[pos]["ts"]<=until:
            f = fills[pos]
            symbol,q = f["symbol"],f["qty"]
            require(f["side"]=="SELL" and last<=f["ts"] and 0<q<=left.get(symbol,0),"sell mismatch")
            last = f["ts"]
            left[symbol] -= q
            if not left[symbol]:
                del left[symbol]
            if not left:
                result["completed_ns"] = last-start
            pos += 1
        result[str(h) if h else "end"] = point()
    require(pos==len(fills),"late fill")
    result["lots"] = left
    return result


def collect(s, rows, prior):
    events = {e.tag.partition(":")[0]:e for e in s.cr_events_log if e.status=="ACCEPTED"}
    trades = defaultdict(list)
    for f in s.trades_log:
        if f["symbol"]!=ETF and f["side"]=="SELL":
            trades[f["tag"].partition(":")[0]].append(f)
    out = {}
    for row in rows:
        k = row["arb_id"]
        t = s.strategy.round_triggers[k]
        event = events.get(k)
        require(row["accepted"]==(event is not None),"receipt")
        if event is None:
            continue
        require(t["start_ts"]<=event.ts<=s.end,"time")
        if event.direction=="REDEEM":
            prices = {c:s.market.get(c).pre_close for c in event.physical_deliveries}
            rec = sales(event.ts,s.end,event.physical_deliveries,prices,trades[k])
            require(rec["lots"]==prior[k]["lots"],"end stock")
            rec.update(raw_gap=t["residual_value"],stress=t["stress_loss"])
        else:
            require(event.direction=="CREATE","direction")
            # At entry, the unswept part of each optional line is the forecast.
            qty = t["basket_quantities"]
            costs = D(0)
            shares = excess = reduced = 0
            for c in s.pcf.components:
                if c.substitute_flag.value!="ALLOW" or not c.shares:
                    continue
                predicted = c.shares - qty.get(c.symbol,0)
                actual = event.cash_substitutions.get(c.symbol,{}).get("shares",0)
                shares += predicted
                excess += max(0,actual-predicted)
                reduced += max(0,predicted-actual)
                if predicted:
                    price = s.market.get(c.symbol).pre_close
                    require(price>0,"reference")
                    costs += predicted*price
            rec = dict(receipt=event.ts,forecast_ref=costs,forecast_qty=shares,
                       excess=excess,reduced=reduced,deposit=event.sub_deposit_frozen)
        out[k] = rec
    require(set(out)==set(events),"missing round")
    return out


def run_day(base,day,accounts,prev,frozen,prior):
    folder,pcf = op.inputs(base,day)
    require(not (folder/"substitution_confirmations.json").exists(),"changed inputs")
    cfg = ph.panel_run.config(day)
    params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="residual",
                  rejection_retry_ns=5_000_000_000)
    due = ph._calendar(CAL,[date.fromisoformat(day)])
    before = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values()))-set(pcf.all_symbols())
    sessions = []
    for arm,p in accounts.items():
        p.rollover_day()
        p.peak_cash_used = p.initial_cash-p.cash_available
        sessions.append(op.op.AuditSession([],pcf,p,ph.CreationRedemptionEngine(settlement_date=due),
            ph.Strategy(arm,False,params),ph.FeeSchedule(),ph.ArbRiskGuard(cfg.risk),
            etf_mode="l3_fifo",equity_grid_ns=cfg.execution.equity_grid_ns))
    ph.phase_stream.run(sessions,ph.phase_stream.stream(folder,pcf,extra),ph.Signals(sessions,params).deliver)
    data = {}
    for arm,s in zip(accounts,sessions):
        now = ph.account(s,before[arm],prev[arm])
        prev[arm] = now["daily"]["equity"]
        ref = frozen[arm]
        old = prior[arm]
        require(json.loads(json.dumps(now["daily"],default=str))==ref["daily"]==old["daily"],"daily")
        require(json.loads(json.dumps(op.strip_ids(now["trades"]),default=str))==op.strip_ids(ref["trades"]),"rounds")
        orders = s.messages.hexdigest()
        fills = hashlib.sha256(repr(s.trades_log).encode()).hexdigest()
        require(orders==old["orders_sha"] and fills==old["fills_sha"],"execution")
        results = collect(s,now["trades"],{r["arb_id"]:r for r in ref["trades"]})
        data[arm] = dict(orders=orders,fills=fills,rounds=results)
    return data


def block(base, days, dest):
    arms = ("base","dynamic") if days in ph.BLOCKS else ("base",)
    accounts = {k:ph.MultiAssetPortfolio(op.CAPITAL) for k in arms}
    prev = dict.fromkeys(arms,D(op.CAPITAL))
    trace = dest.parent/op.REFERENCE/"summary.json"
    original = dest.parent/SOURCE/"summary.json"
    require(sha(trace)==op.REF_SHA and sha(original)==EXPECTED, "prior receipts")
    frozen = json.loads(trace.read_text())["days"]
    baseline = json.loads(original.read_text())["days"]
    for day in days:
        row = run_day(base,day,accounts,prev,frozen[day],baseline[day]["arms"])
        ph.save(dest,day,row)
        print("Verified",day,sum(len(r["rounds"]) for r in row.values()),flush=True)


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"direction",workspace)
    gate = workspace/"outputs"/ph.SOURCE/"summary.json"
    require(json.loads((ROOT/"receipt.json").read_text())==dict(source=ph.SOURCE,digest=sha(gate)),"receipt")
    require(ph.verify_gate(gate)["metadata"]==train_gate.metadata(base),"metadata")
    days = sum(op.BLOCKS,())
    require(len(days)==len(set(days))==32 and all(d[:6] in ("202607","202608") for d in days),"dates")
    code = {str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ph.BT/"src/hft_platform/arb").glob("*.py")),
        ph.BT/"configs/runs/arb_159915.yaml",*sorted(ph.SUITE.glob("*.py")),*sorted((ROOT/"arbbench").glob("*.py"))]}
    record("direction","panel",days,run_id=tag,code=code,blocks=op.BLOCKS,protocol=sha(ROOT/PROTOCOL))
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    with ProcessPoolExecutor(2,mp_context=get_context("spawn"),max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block,base,b,dest) for b in sorted(op.BLOCKS,key=len,reverse=True)]
        for job in as_completed(jobs):
            job.result()
    data = {d:json.loads((dest/(d+".json")).read_text()) for d in sorted(days)}
    ph.save(dest,"summary",dict(run_id=tag,code=code,source=SOURCE,digest=EXPECTED,trace=op.REF_SHA,
                               protocol=sha(ROOT/PROTOCOL),days=data))
    (dest/"report.md").write_text("# Frozen directional diagnostics\n32 matched days.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"direction","direction_run",pack))
