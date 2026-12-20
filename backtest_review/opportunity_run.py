"""Replay frozen arms and independent observation twins on one immutable market feed."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
from decimal import Decimal as D
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import shutil

from arbbench.panel import CAL, ETF, STORE
from arbbench.protocol import ROOT, RESULT, guard, record, sha
from backtest_review import phase_run as ph, train_gate, nas_check, opportunity as op
from backtest_review.verify_cash import read_pcf
from backtest_review.pilot_input import require
from hft_platform.arb.pcf import PCFSnapshot

BLOCKS = ph.BLOCKS + ph.pilot.WINDOWS
CAPITAL = ph.pilot.CAPITAL
REFERENCE = "trace_9d4151078cd3"
REF_SHA = "31b9749bd13e1940bdefaef2ea36c6c36002536a0740c42ba392498cdb8551a1"


def pack(path):
    ph.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for name in ("opportunity","opportunity_run"):
            rel = "backtest_review/"+name+".py"
            z.write(ROOT/rel,rel)


def inputs(base,day):
    guard("panel",[day])
    known = train_gate.recovery()[0][day]
    require(day in sum(BLOCKS,()) and not known["halted"] and known["coverage"]==1
            and set(known["sha256"])==train_gate.FILES,day)
    folder = base/train_gate.ARCHIVE/STORE.relative_to(ROOT)/ETF/day
    for name,digest in known["sha256"].items():
        src = folder/name
        require(src.resolve(strict=True)==src and sha(src)==digest,(day,name))
    pcf = PCFSnapshot.from_dict(json.loads((folder/"pcf.json").read_text()))
    require(pcf==read_pcf(day) and pcf.unit_shares==1000000 and pcf.nav_per_basket>0,"pcf")
    return folder,pcf


def strip_ids(rows):
    return [{k:v for k,v in t.items() if k not in ("cr_id","lots")} for t in rows]


def audit(control,live,old,now):
    require(control.events==live.events and control.messages.digest()==live.messages.digest(),"order stream")
    require(control.trades_log==live.trades_log and control.equity_curve==live.equity_curve,"fills or equity")
    require(old["daily"]==now["daily"] and strip_ids(old["trades"])==strip_ids(now["trades"]),"trade drift")
    require(control.by_id==live.by_id,"risk drift")
    return dict(events=live.events,orders_sha=live.messages.hexdigest(),
                fills_sha=hashlib.sha256(repr(live.trades_log).encode()).hexdigest())


def detail(watch,arm,s,report):
    hits = watch.opened[arm]
    fills = Counter(f["tag"].partition(":")[0] for f in s.trades_log)
    require(set(hits)=={t["arb_id"] for t in report["trades"]},"open link")
    rows = []
    for t in report["trades"]:
        k = t["arb_id"]
        x = hits[k]
        require(x["ts"]==t["start_ts"] and x["direction"]==t["direction"] and x["power"]==t["power"]
                and x["threshold_bp"]==t["bp"] and x["effective_depth"]==t["depth"],"trigger")
        items = [i for i in s.portfolio.pending_settlements
                 if i.cr_id==t["cr_id"] and i.kind.endswith("_CASH_SUB")]
        rows.append(dict(arb_id=k,**x,accepted=t["accepted"],fills=fills[k],rejects=dict(s.by_id[k]),
                         actual_sub_qty=sum(i.shares for i in items) if t["accepted"] else None,
                         actual_sub_ref=sum(i.reference_amount for i in items) if t["accepted"] else None,
                         actual_deposit=sum(i.frozen_amount for i in items) if t["accepted"] else None,
                         marked_open_day=t["net_pnl"]))
    return rows


def run_day(base,day,accounts,prev,dest,ref):
    folder,pcf = inputs(base,day)
    cfg = ph.panel_run.config(day)
    require(cfg.risk.max_unhedged_notional==5000000 and cfg.execution.equity_grid_ns==10**9,"risk")
    params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="residual",
                  rejection_retry_ns=5_000_000_000)
    before = deepcopy(accounts)
    due = ph._calendar(CAL,[date.fromisoformat(day)])
    extra = set().union(*(p.last_marks for p in accounts.values()))-set(pcf.all_symbols())
    def session(arm,p):
        p.rollover_day()
        p.peak_cash_used = p.initial_cash-p.cash_available
        return op.AuditSession([],pcf,p,ph.CreationRedemptionEngine(settlement_date=due),
            ph.Strategy(arm,False,params),ph.FeeSchedule(),ph.ArbRiskGuard(cfg.risk),
            etf_mode="l3_fifo",equity_grid_ns=cfg.execution.equity_grid_ns)
    controls = [session(k,deepcopy(p)) for k,p in accounts.items()]
    sessions = [session(k,p) for k,p in accounts.items()]
    control = ph.Signals(controls,params)
    fields = op.MARKET.split()+[side+k for side in ("p_","d_") for k in op.LEG.split()]
    m = op.Writer(ROOT/(day+"_market.parquet"),fields)
    a = op.Writer(ROOT/(day+"_decisions.parquet"),op.DECISIONS.split())
    watch = op.Watch(sessions,params,m,a)
    def deliver(event):
        control.deliver(event)
        watch.deliver(event)
    ph.phase_stream.run(controls+sessions,ph.phase_stream.stream(folder,pcf,extra),deliver)
    m.close()
    a.close()
    out = dict(callbacks=m.n,decisions=a.n,arms={},files={},sides={})
    for b,name in op.SIDES.items():
        out["sides"][name] = dict(**watch.stats[b].summary(),bands=dict(watch.bands[b]))
    require(a.n==len(accounts)*sum(v["updates"] for v in out["sides"].values()),"decision count")
    for arm,c,s in zip(accounts,controls,sessions):
        old,now = [ph.account(t,before[arm],prev[arm]) for t in (c,s)]
        fingerprint = audit(c,s,old,now)
        frozen = ref[arm]
        require(json.loads(json.dumps(now["daily"],default=str))==frozen["daily"],(day,arm,"daily drift"))
        require(json.loads(json.dumps(strip_ids(now["trades"]),default=str))==strip_ids(frozen["trades"]),
                (day,arm,"round drift"))
        prev[arm] = now["daily"]["equity"]
        out["arms"][arm] = dict(**fingerprint,daily=now["daily"],opens=detail(watch,arm,s,now))
    for name,n in (("market",m.n),("decisions",a.n)):
        path = ROOT/(day+"_"+name+".parquet")
        require(op.pq.ParquetFile(path).metadata.num_rows==n,"storage")
        target = dest/path.name
        shutil.copyfile(path,target)
        digest = sha(path)
        require(digest==sha(target),"archive transfer")
        out["files"][name] = dict(rows=n,bytes=path.stat().st_size,sha=digest)
    return out


def block(base,days,dest):
    arms = ("base","dynamic") if days in ph.BLOCKS else ("base",)
    accounts = {k:ph.MultiAssetPortfolio(CAPITAL) for k in arms}
    prev = dict.fromkeys(arms,D(CAPITAL))
    path = dest.parent/REFERENCE/"summary.json"
    require(sha(path)==REF_SHA,"history")
    frozen = json.loads(path.read_text())["days"]
    for d in days:
        start = monotonic()
        row = run_day(base,d,accounts,prev,dest,frozen[d])
        ph.save(dest,d,row)
        print(d,round(monotonic()-start),row["callbacks"],row["decisions"],flush=True)
    return days[0]


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"opps",workspace)
    path = workspace/"outputs"/ph.SOURCE/"summary.json"
    receipt = json.loads((ROOT/"receipt.json").read_text())
    require(receipt==dict(source=ph.SOURCE,digest=sha(path)), "gate")
    require(ph.verify_gate(path)["metadata"]==train_gate.metadata(base),"metadata")
    days = sum(BLOCKS,())
    code = {str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ph.BT/"src/hft_platform/arb").glob("*.py")),
            ph.BT/"configs/runs/arb_159915.yaml",*sorted(ph.SUITE.glob("*.py")),*sorted((ROOT/"arbbench").glob("*.py"))]}
    record("opportunity_pairs","panel",days,run_id=tag,code=code,blocks=BLOCKS)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    with ProcessPoolExecutor(2,mp_context=get_context("spawn"),max_tasks_per_child=1) as pool:
        tasks = [pool.submit(block,base,b,dest) for b in (BLOCKS[0],*sorted(BLOCKS[1:],key=len,reverse=True))]
        for job in as_completed(tasks):
            print("Closed",job.result(),flush=True)
    data = {d:json.loads((dest/(d+".json")).read_text()) for d in days}
    ph.save(dest,"summary",dict(run_id=tag,receipt=receipt,code=code,blocks=BLOCKS,days=data,ref=REF_SHA))
    (dest/"report.md").write_text("# Opportunity audit\n\nAll twins and archived rounds matched.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"opps","opportunity_run",pack))
