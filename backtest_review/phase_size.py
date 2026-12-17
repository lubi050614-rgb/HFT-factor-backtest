"""Post-hoc stock execution sensitivity on the same training blocks. No new dates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json
from multiprocessing import get_context
from pathlib import Path
import re
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.panel import CAL,ETF
from arbbench.protocol import ROOT,guard,record,sha
from backtest_review import phase_run as runner, phase_stream, nas_check, train_gate
from backtest_review.phase_policy import Strategy, Signals, Session
from backtest_review.pilot_input import require
from hft_platform.arb import (MultiAssetPortfolio, FeeSchedule, CreationRedemptionEngine, ArbRiskGuard)
from hft_platform.arb.runner import _calendar

MODES = ("dynamic","sized")
RULE = "Limit stock sell IOC to visible local bids at limit or better, round down to 100, fallback on sub-lot"


def clip(order, book):
    if order.symbol==ETF or order.side!="SELL":
        return order
    available = sum(q for p,q in book.bids[:10] if p>=order.price)
    if 100<=available<order.qty:
        return replace(order,qty=available//100*100)
    return order


class StockEntry(Strategy):
    def __init__(self,mode,options):
        super().__init__("dynamic",False,options)
        self.sized = mode=="sized"
        self.tasks = {}
        self.left = Counter()
        self.changed = 0

    def on_cr_event(self,ctx,event):
        if event.direction=="REDEEM" and event.status=="ACCEPTED" and event.physical_deliveries:
            require(not self.left,"Overlapping basket")
            self.left = Counter(event.physical_deliveries)
            self.tasks[self.arb_id] = dict(start=ctx.now,qty=sum(self.left.values()),initial=0,
                                           filled=0,within_5s=0,completed=None)
        return super().on_cr_event(ctx,event)

    def _sell(self,ctx,action):
        intent = super()._sell(ctx,action)
        if self.sized and intent and self.state=="SELLING_BASKET" and self.arb_id in self.tasks:
            orders = tuple(clip(o,ctx.market.get(o.symbol)) for o in intent.orders)
            self.changed += sum(x.qty!=y.qty for x,y in zip(intent.orders,orders))
            return replace(intent,orders=orders)
        return intent

    def on_order_event(self,ctx,event):
        if (event.side=="SELL" and event.symbol!=ETF and event.status in ("PARTIAL_FILL","FILLED")
                and self.arb_id in self.tasks):
            rec = self.tasks[self.arb_id]
            require(0<event.qty<=self.left[event.symbol],"Oversell")
            self.left[event.symbol] -= event.qty
            if not self.left[event.symbol]:
                del self.left[event.symbol]
            rec["filled"] += event.qty
            if event.tag.endswith(":BASKET_SELL"):
                rec["initial"] += event.qty
            age = ctx.now-rec["start"]
            if age<=5_000_000_000:
                rec["within_5s"] += event.qty
            if not self.left:
                rec["completed"] = age
        return super().on_order_event(ctx,event)


def pack(path,source):
    require(re.fullmatch("phase_[0-9a-f]{12}",source),"Bad phase ID")
    record("phase_stock_followup","panel",runner.DAYS,source=source,rule=RULE,compare=MODES)
    runner.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        name = "backtest_review/phase_size.py"
        z.write(ROOT/name,name)
        z.writestr("phase_source.json",json.dumps(dict(source=source,digest=sha(ROOT/"outputs"/source/"summary.json"))))


def paired_day(base,day,accounts,prev,known):
    guard("panel",[day])
    train_gate.copy_day(base,day,known)
    folder,pcf = runner.Experiment(known).prepare(day)
    cfg = runner.panel_run.config(day)
    require(cfg.risk.max_unhedged_notional==5000000 and cfg.execution.equity_grid_ns==10**9,"Risk drift")
    options = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="residual",
                   rejection_retry_ns=5_000_000_000)
    due = _calendar(CAL,[date.fromisoformat(day)])
    before = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values()))-set(pcf.all_symbols())
    sessions = []
    for k,p in accounts.items():
        p.rollover_day()
        p.peak_cash_used = p.initial_cash-p.cash_available
        sessions.append(Session([],pcf,p,CreationRedemptionEngine(settlement_date=due),
                        StockEntry(k,options),FeeSchedule(),ArbRiskGuard(cfg.risk),
                        etf_mode="l3_fifo",equity_grid_ns=cfg.execution.equity_grid_ns))
    phase_stream.run(sessions,phase_stream.stream(folder,pcf,extra),Signals(sessions,options).deliver)
    rows = {}
    for k,s in zip(accounts,sessions):
        row = runner.account(s,before[k],prev[k])
        filled_oids = {f["order_id"] for f in s.trades_log}
        row.update(tasks=s.strategy.tasks,changed=s.strategy.changed,
                   stock_sell_orders=sum(o.side=="SELL" and o.symbol!=ETF and o.status=="PENDING_NEW"
                                         for o in s.orders_log),
                   stock_sell_partials=sum(o.side=="SELL" and o.symbol!=ETF and o.status=="CANCELLED"
                              and o.order_id in filled_oids
                              for o in s.orders_log))
        rows[k]=row
    return rows


def block(base,days,original,dest):
    known,_ = train_gate.recovery()
    dates = [date.fromisoformat(day) for day in days]
    due = _calendar(CAL,dates)
    require(all(due(d,1)==n for d,n in zip(dates,dates[1:])),"Calendar")
    accounts = {k:MultiAssetPortfolio(runner.pilot.CAPITAL) for k in MODES}
    prev = dict.fromkeys(MODES,D(runner.pilot.CAPITAL))
    result = {}
    for day in days:
        start = monotonic()
        pair = paired_day(base,day,accounts,prev,known[day])
        check = json.loads(json.dumps(pair["dynamic"],default=str))
        control = original[day]
        require(check["daily"]==control["daily"],("Control drift",day))
        for a,b in zip(check["trades"],control["trades"],strict=True):
            require(all(a[k]==v for k,v in b.items() if k!="cr_id"),("Round drift",day))
        result[day] = pair
        prev = {k:r["daily"]["equity"] for k,r in pair.items()}
        runner.save(dest,day,pair)
        print(day,round(monotonic()-start),pair["sized"]["changed"],
              [r["stock_sell_partials"] for r in pair.values()],flush=True)
    runner.finish_block(result,accounts)
    return days[0]


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"sizing",workspace)
    meta = json.loads((ROOT/"phase_source.json").read_text())
    source = workspace/"outputs"/meta["source"]/"summary.json"
    require(sha(source)==meta["digest"],"Parent drift")
    data = json.loads(source.read_text())
    require(data["run_id"]==meta["source"] and set(data["days"])==set(runner.DAYS),"Dates")
    receipt = workspace/"outputs"/runner.SOURCE/"summary.json"
    require(sha(receipt)==data["receipt"]["digest"],"Admission drift")
    require(runner.verify_gate(receipt)["metadata"]==train_gate.metadata(base),"Metadata drift")
    for k,v in data["code"].items():
        require(sha(ROOT/k)==v,("Code drift",k))
    with ProcessPoolExecutor(2,mp_context=get_context("spawn"),max_tasks_per_child=1) as pool:
        tasks = [pool.submit(block,base,b,{d:data["days"][d]["dynamic"] for d in b},dest)
                 for b in sorted(runner.BLOCKS,key=len,reverse=True)]
        for t in as_completed(tasks):
            print("Reconciled",t.result(),flush=True)
    days = {d:json.loads((dest/(d+".json")).read_text()) for d in runner.DAYS}
    runner.save(dest,"summary",dict(meta,run_id=tag,rule=RULE,code=sha(Path(__file__)),days=days))
    (dest/"report.md").write_text("# Stock order sizing\n\nAll paired controls passed.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote",help=argparse.SUPPRESS)
    parser.add_argument("--workspace",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    elif args.source:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"sizing","phase_size",
                                            lambda p:pack(p,args.source))
        data = json.loads((folder/"summary.json").read_text())
        require(data["run_id"]==tag and data["source"]==args.source,"Run mismatch")
        print(tag,len(data["days"]))
    else:
        parser.error("Supply --source phase_<run ID>")
