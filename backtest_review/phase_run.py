"""Two frozen execution experiments, six independent July-August training blocks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
from decimal import Decimal as D
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench import panel_run
from arbbench.panel import CAL, ETF
from arbbench.protocol import ROOT, BT, RESULT, guard, record, sha
from backtest_review import crossday, train_gate, train_budget as pilot, nas_check, phase_stream
from backtest_review.exit_budget import Experiment
from backtest_review.phase_policy import ARMS, Session, Strategy, Signals
from backtest_review.pilot_input import require
from hft_platform.arb import (MultiAssetPortfolio, FeeSchedule, CreationRedemptionEngine, ArbRiskGuard)
from hft_platform.arb.analytics import _analyze
from hft_platform.arb.runner import _calendar

BLOCKS = tuple(tuple("2026"+v for v in row.split()) for row in (
    "0716 0717 0720 0721 0722","0724 0727 0728","0731","0810 0811 0812 0813 0814 0817 0818",
    "0820 0821 0824 0825","0828 0831"))
DAYS = sum(BLOCKS,())
REG = "20260702"
SOURCE = "admit_7d8c26774b8a"
SUITE = Path(__file__).parent
PLAN = dict(blocks=BLOCKS,arms=ARMS,capital=pilot.CAPITAL,primary="terminal equity change by block",
            reference="base",pause="stop at first skipped baseline opening for remainder of block",
            debit="reported ETF purchases by price",depth="debit and 110% ETF depth",
            reserve="depth and keep 10% initial capital available",
            dynamic="reserve and 1+2*clip(1-power/initial,0,1) bp",
            diagnostic="sum excluding largest winning block, carried inventory, announcements and fees",
            excluded=pilot.DAYS, regression=REG)


def verify_gate(path):
    data = pilot.admission(path,SOURCE)
    known,failed = train_gate.recovery()
    expected = set(known)-set(pilot.DAYS)-{k for k,v in known.items() if v["halted"]}
    require(len(DAYS)==len(set(DAYS))==22 and set(DAYS)==expected and not expected.intersection(failed),
            "Unexpected training dates")
    for day in DAYS:
        r = data["days"][day]
        m = r["replay"]
        require(r["status"]=="verified" and r["sha256"]==known[day]["sha256"]
                and r["rows"]==known[day]["rows"] and m["symbol"]==ETF
                and m["trades"]==m["engine_trades"]>0 and m["bbo_checked"]==m["bbo_matched"]>0
                and m["source_volume"]==m["engine_volume"]>0,day)
    return data


def pack(path):
    record("phase_plan","panel",train_gate.DAYS,**PLAN)
    manifest = json.loads((SUITE/"budget_1217/manifest.json").read_text())["summaries"]
    for tag in (SOURCE,"budget_4fbc79d9636a","debit_caf6b9cbf57d"):
        src = ROOT/"outputs"/tag/"summary.json"
        require(sha(src)==manifest[tag],tag)
    verify_gate(ROOT/"outputs"/SOURCE/"summary.json")
    pilot.pack(path,SOURCE)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for module in ("phase_run","phase_stream","phase_policy","discount_probe","pilot_input"):
            name = f"backtest_review/{module}.py"
            z.write(ROOT/name,name)
        z.writestr("phase_refs.json",json.dumps(manifest))


def account(s, before, previous):
    st,p = s.strategy,s.portfolio
    marks = p.last_marks
    missing = s.risk_guard.exposures(p,s.market)[3]
    require(not missing and not p.peak_shortfall and not s.working_orders,"Incomplete account")
    held = {k:v.total() for k,v in p.positions.items() if v.total()}
    require(not set(held)-s.market.marks().keys(),"Missing closing price")
    trips = _analyze(s.orders_log,s.trades_log,s.cr_events_log,ETF,p,marks,D(0),st.round_triggers)
    equity = s.equity_curve[-1]["equity"]
    pnl = equity-previous
    require(len(trips)==len(st.openings)==st.daily_rounds and equity==p.total_equity(marks),"Trade count")
    parts = crossday.attribute(before,p,trips,pnl)
    accepted = {e.tag.partition(":")[0]:e for e in s.cr_events_log if e.status=="ACCEPTED"}
    require(sum(t["fees_and_tax"] for t in trips)==sum(p.fees.values())-sum(before.fees.values()),"Fees")
    rows = []
    for t in trips:
        key = t["arb_id"]
        buy,sell = s.etf_bought[key],s.etf_sold[key]
        rows.append(dict(**t,**st.openings[key],buy=buy,sell=sell,accepted=key in accepted,
                         cr_id=accepted[key].cr_id if key in accepted else ""))
    samples = s.equity_curve
    d = dict(pnl=pnl,equity=equity,rounds=len(rows),cr=len(accepted),orders=s.risk_guard.orders,
             fills=len(s.trades_log),fees=sum(t["fees_and_tax"] for t in trips),
             discounts=sum(t["direction"]=="DISCOUNT" for t in rows),
             partial_buys=sum(0<t["buy"]<t["etf_shares"] for t in rows),
             partial_orders=sum(s.partial_orders.values()),cr_rejected=len(s.cr_events_log)-len(accepted),
             sell_incomplete=sum(t["direction"]=="PREMIUM" and t["accepted"] and t["sell"]<t["etf_shares"]
                                 for t in rows),
             rejections=sum(s.rejections.values()),risk_batches=s.batches["max_unhedged_notional"],
             buying_power=p.buying_power,cash_peak=p.peak_cash_used,etf=held.get(ETF,0),holdings=len(held),
             inventory_value=sum(v*marks[k] for k,v in held.items()),pending=sum(not i.settled for i in p.pending_settlements),
             unannounced=sum(i.kind=="CASH_COMPONENT_DIFF" and i.announced_amount is None for i in p.pending_settlements),
             pending_value=p.pending_net_value(marks),pending_delta=samples[-1]["pending_delta"],
             peak_net=max(x["unhedged_notional"] for x in samples),peak_gross=max(x["gross_notional"] for x in samples),
             above=sum(x["unhedged_notional"]>5_000_000 for x in samples),paused=st.paused,
             **parts)
    return dict(daily=d,trades=rows,filtered=st.filtered,rejection_reasons=s.rejections,
                partial_by_kind=s.partial_orders)


def run_day(base,day,accounts,prev,paused,ref=False,*,observer=None):
    guard("panel",[day])
    known = train_gate.recovery()[0][day]
    train_gate.copy_day(base,day,known)
    folder,pcf = Experiment(known).prepare(day)
    cfg = panel_run.config(day)
    require(cfg.risk.max_unhedged_notional==5000000 and cfg.execution.equity_grid_ns==10**9
            and pcf.unit_shares==1000000 and pcf.nav_per_basket>0, "Config drift")
    params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="residual",
                  rejection_retry_ns=5_000_000_000)
    due = _calendar(CAL,[date.fromisoformat(day)])
    previous = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values()))-set(pcf.all_symbols())
    sessions = []
    for arm,p in accounts.items():
        p.rollover_day()
        p.peak_cash_used = p.initial_cash-p.cash_available
        sessions.append(Session([],pcf,p,CreationRedemptionEngine(settlement_date=due),
                        Strategy(arm,arm=="pause" and paused,params),FeeSchedule(),ArbRiskGuard(cfg.risk),
                        etf_mode="l3_fifo",equity_grid_ns=cfg.execution.equity_grid_ns))
    scan = Signals(sessions,params)
    phase_stream.run(sessions,phase_stream.stream(folder,pcf,extra),scan.deliver)
    rows = {arm:account(s,previous[arm],prev[arm]) for arm,s in zip(accounts,sessions)}
    if observer is not None:
        for arm,s in zip(accounts,sessions):
            observer(arm,s,rows[arm])
    if ref:
        return rows
    return accounts,rows


def regression(base,workspace):
    refs = json.loads((ROOT/"phase_refs.json").read_text())
    arms = {"base":"budget_4fbc79d9636a","debit":"debit_caf6b9cbf57d"}
    result = run_day(base,REG,{k:MultiAssetPortfolio(pilot.CAPITAL) for k in arms},
                     dict.fromkeys(arms,D(pilot.CAPITAL)),False,True)
    for arm,source in arms.items():
        path = workspace/"outputs"/source/"summary.json"
        require(sha(path)==refs[source],"Regression source")
        row = json.loads(path.read_text())["days"][REG]
        orig = row["diagnostics"] if arm=="debit" else row["diagnostics"]["residual"]
        daily = row["daily"] if arm=="debit" else row["daily"]["residual"]
        new = result[arm]
        for k in ("pnl","equity","orders","fills","cr","rounds","peak_net","peak_gross",
                  "buying_power","cash_peak","pending","unannounced","pending_delta"):
            require(D(new["daily"][k])==D(daily[k]),(arm,k,new["daily"][k],daily[k]))
        for a,b in zip(new["trades"],orig["trades"],strict=True):
            for key,value in b.items():
                if isinstance(a[key],D):
                    value = D(value)
                require(a[key]==value,(arm,key,a[key],value))
    return {k:r["daily"]["rounds"] for k,r in result.items()}


def finish_block(result,accounts):
    for arm,p in accounts.items():
        by_id = defaultdict(list)
        for i in p.pending_settlements:
            by_id[i.cr_id].append(i)
        cash = D(0)
        for row in result.values():
            for t in row[arm]["trades"]:
                cash += t["stock_cash_flow"]+t["etf_cash_flow"]-t["fees_and_tax"]
                if t["accepted"]:
                    for i in by_id.pop(t["cr_id"],[]):
                        cash += i.signed_value(p.last_marks)
        end = list(result.values())[-1][arm]["daily"]
        require(not by_id and cash+end["inventory_value"]==end["equity"]-pilot.CAPITAL,
                (arm,"Window mismatch",cash,end["inventory_value"],end["equity"]-pilot.CAPITAL))


def block(base,days,dest):
    dates = [date.fromisoformat(day) for day in days]
    due = _calendar(CAL,dates)
    require(all(due(d,1)==n for d,n in zip(dates,dates[1:])),"Discontinuous window")
    accounts = {k:MultiAssetPortfolio(pilot.CAPITAL) for k in ARMS}
    prev = dict.fromkeys(ARMS,D(pilot.CAPITAL))
    paused = False
    result = {}
    for day in days:
        start = monotonic()
        accounts,rows = run_day(base,day,accounts,prev,paused)
        paused = rows["pause"]["daily"]["paused"]
        prev = {k:r["daily"]["equity"] for k,r in rows.items()}
        result[day] = rows
        print(day,round(monotonic()-start),[r["daily"]["rounds"] for r in rows.values()],flush=True)
        save(dest,day,rows)
    finish_block(result,accounts)
    save(dest,"block_"+days[0],dict(days=days,reconciled=True))
    return days[0]


def save(dest,name,data):
    tmp = dest/(name+".part")
    tmp.write_text(json.dumps(data,default=str,ensure_ascii=True))
    tmp.replace(dest/(name+".json"))


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"phase",workspace)
    receipt = json.loads((ROOT/"receipt.json").read_text())
    path = workspace/"outputs"/SOURCE/"summary.json"
    require(receipt==dict(source=SOURCE,digest=sha(path)),"Different admission")
    require(verify_gate(path)["metadata"]==train_gate.metadata(base),"Metadata drift")
    files = [*sorted((BT/"src/hft_platform/arb").glob("*.py")),BT/"configs/runs/arb_159915.yaml",
             *sorted(SUITE.glob("*.py")),*sorted((ROOT/"arbbench").glob("*.py"))]
    code = {str(p.relative_to(ROOT)):sha(p) for p in files}
    record("phases","panel",DAYS,run_id=tag,code=code,**PLAN)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    ctx = get_context("spawn")
    with ProcessPoolExecutor(1,mp_context=ctx) as pool:
        check = pool.submit(regression,base,workspace).result()
    print("Regression",check,flush=True)
    with ProcessPoolExecutor(2,mp_context=ctx,max_tasks_per_child=1) as pool:
        tasks = [pool.submit(block,base,b,dest) for b in sorted(BLOCKS,key=len,reverse=True)]
        for t in as_completed(tasks):
            print("Reconciled",t.result(),flush=True)
    days = {d:json.loads((dest/(d+".json")).read_text()) for d in DAYS}
    save(dest,"summary",dict(run_id=tag,plan=PLAN,receipt=receipt,regression=check,code=code,days=days))
    (dest/"report.md").write_text("# Phase 1 and 2\n\nSix blocks, all accounts reconciled.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote",help=argparse.SUPPRESS)
    parser.add_argument("--workspace",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"phase","phase_run",pack)
        data = json.loads((folder/"summary.json").read_text())
        require(data["run_id"]==tag and set(data["days"])==set(DAYS),"Coverage")
        print(tag,len(DAYS),len(ARMS))
