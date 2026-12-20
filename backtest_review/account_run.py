"""Account replay with an explicit local decision clock. Research only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal as D
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import ROOT, RESULT, record, sha
from arbbench.panel import ETF, CAL
from backtest_review import direction_run as dr, phase_run as ph, phase_policy as policy
from backtest_review import nas_check, train_gate
from backtest_review.pilot_input import require
from hft_platform.arb.engine import _REPORT

op = dr.op
PLAN = "research-plan/ACCOUNT_PROTOCOL.md"
ARMS = ("base","delay","fresh","gap","fresh_gap","fresh_cash")
WAIT = 1_000_000
CUT = D("0.06116718883312189159848487185")


def pack(path):
    dr.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/account_run.py")
        z.write(ROOT/PLAN,PLAN)


@dataclass(frozen=True)
class Wake:
    ts: int
    seq: int
    premium: bool
    depth: int
    old: object
    market: object
    intent: object


class Session(op.op.AuditSession):
    # Use the existing local report queue so a wake precedes quotes at its deadline.
    def _report(self,data):
        if isinstance(data,Wake):
            self._callback(self.strategy.resume,data)
        else:
            super()._report(data)


class Feed(ph.Signals):
    seq = 0

    def deliver(self,event):
        self.seq += 1
        super().deliver(event)


def fraction(signal):
    return sum((l.residual_value-l.stress_loss for l in signal._legs[False].values()),D(0))/signal._totals[False]


class Entry(ph.Strategy):
    def __init__(self,name,params):
        super().__init__("base",False,params)
        self.name = name
        self.stats = Counter()
        self.links = {}

    def submit(self,ctx,signal,b,depth,risk,seq,ts):
        if not b and self.name in ("gap","fresh_gap") and fraction(signal)>=CUT:
            self.stats["gap_skip"] += 1
            return
        if not b and self.name=="fresh_cash":
            # Only the private callback view is changed.
            ctx.portfolio.cash_available -= D(op.CAPITAL)/10
        action = super().admit(ctx,signal,b,depth,1,risk)
        if action:
            legs = signal._legs[b]
            self.links[self.arb_id] = dict(seq=seq,trigger=ts,send=ctx.now,
                ratio=None if b else fraction(signal),
                forecast=sum(self._components[k].shares-l.qty for k,l in legs.items()
                             if b and self._components[k].substitute_flag.value=="ALLOW"),
                deposit=sum(l.deposit for l in legs.values()) if b else 0)
        return action

    def admit(self,ctx,signal,premium,depth,bp,risk):
        if self.name in ("base","gap"):
            return self.submit(ctx,signal,premium,depth,risk,signal.seq,ctx.now)
        # Probe the original strategy without advancing any account or strategy state.
        probe = copy(self)
        probe._legs = self._legs.copy()
        probe._totals = self._totals.copy()
        probe.opening_risk,probe.openings = {},{}
        probe.round_triggers = self.round_triggers.copy()
        intent = ph.Strategy.admit(probe,ctx,signal,premium,depth,bp,risk)
        if not intent:
            return
        old = SimpleNamespace(_legs=probe._legs,_totals=probe._totals,_expiry=probe._expiry)
        self.stats["wait"] += 1
        self.paused = True
        self.session._push(ctx.now+WAIT,_REPORT,Wake(ctx.now,signal.seq,premium,depth,old,ctx.market,intent))

    def resume(self,ctx,w):
        require(self.paused and self.state=="IDLE" and ctx.now==w.ts+WAIT,"wake")
        self.paused = False
        b = w.premium
        risk = policy.substitution_risk(self.session.portfolio,ctx.market,ctx.now,self.stale_ns)
        keep = self.name=="delay"
        signal = w.old if keep else self.feed
        if keep:
            ctx = replace(ctx,market=w.market)
        book = ctx.market.get(ETF)
        if ((ctx.now//10**9+28800)%86400>=self.cutoff or not book or not book.valid or
                ctx.now-book.exch_ts>self.stale_ns or len(signal._legs[b])!=len(self._components)
                or signal._totals[b]<=0 or any(t<ctx.now for t in signal._expiry.values())):
            self.stats["invalid"] += 1
            return
        depth = w.depth
        if not keep:
            limit = policy._limit(book,not b,True,self.sweep_slippage_ticks)
            depth = sum(q for p,q in book.bids[:10] if p>=limit) if b else self.debit.remaining(book,limit)
        before = self.stats["gap_skip"]
        action = self.submit(ctx,signal,b,depth,risk,w.seq,w.ts)
        if action:
            require(not keep or action==w.intent,"changed frozen intent")
            self.stats["sent"] += 1
        elif before==self.stats["gap_skip"]:
            self.stats["declined"] += 1
        return action


def details(s,rows):
    events = {e.tag.partition(":")[0]:e for e in s.cr_events_log if e.status=="ACCEPTED"}
    sells = defaultdict(list)
    for f in s.trades_log:
        if f["symbol"]!=ETF and f["side"]=="SELL":
            sells[f["tag"].partition(":")[0]].append(f)
    out = []
    for t in rows:
        k = t["arb_id"]
        x = s.strategy.links[k]
        require(x["send"]==t["start_ts"] and (k in events)==t["accepted"],"trigger")
        r = dict(**x,arb_id=k,side=t["direction"],accepted=t["accepted"])
        if k in events:
            e = events[k]
            if e.direction=="REDEEM":
                prices = {sym:s.market.get(sym).pre_close for sym in e.physical_deliveries}
                sales = dr.sales(e.ts,s.end,e.physical_deliveries,prices,sells[k])
                for h in (*dr.HORIZONS,"end"):
                    point = sales[str(h)]
                    r["left_"+str(h)] = point["value"] if point else None
            else:
                r["actual"] = sum(v["shares"] for v in e.cash_substitutions.values())
                r["extra"] = e.sub_deposit_frozen-x["deposit"]
        out.append(r)
    return out


def run_day(base,day,accounts,prev,high,ref):
    folder,pcf = op.inputs(base,day)
    require(not (folder/"substitution_confirmations.json").exists(),"changed inputs")
    cfg = ph.panel_run.config(day)
    require(cfg.risk.max_unhedged_notional==5000000 and cfg.execution.equity_grid_ns==10**9,"config")
    params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="residual",
                  rejection_retry_ns=5_000_000_000)
    due = ph._calendar(CAL,[date.fromisoformat(day)])
    before = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values()))-set(pcf.all_symbols())
    sessions = []
    for arm,p in accounts.items():
        p.rollover_day()
        p.peak_cash_used = p.initial_cash-p.cash_available
        s = Session([],pcf,p,ph.CreationRedemptionEngine(settlement_date=due),
                    Entry(arm,params),ph.FeeSchedule(),ph.ArbRiskGuard(cfg.risk),
                    etf_mode="l3_fifo",equity_grid_ns=cfg.execution.equity_grid_ns)
        require(s.entry_latency_ns==2_000_000,"latency")
        sessions.append(s)
    scan = Feed(sessions,params)
    for s in sessions:
        s.strategy.feed,s.strategy.session = scan,s
    ph.phase_stream.run(sessions,ph.phase_stream.stream(folder,pcf,extra),scan.deliver)
    data = {}
    for arm,s in zip(accounts,sessions):
        require(not s.strategy.paused,"timer outstanding")
        now = ph.account(s,before[arm],prev[arm])
        d = now["daily"]
        prev[arm] = d["equity"]
        if arm=="base":
            require(json.loads(json.dumps(d,default=str))==ref["daily"],"base daily")
            require(s.messages.hexdigest()==ref["orders_sha"] and
                    hashlib.sha256(repr(s.trades_log).encode()).hexdigest()==ref["fills_sha"],"execution")
        draw = D(0)
        for v in s.equity_curve:
            high[arm] = max(high[arm],v["equity"])
            draw = max(draw,high[arm]-v["equity"])
        p = s.portfolio
        pending = [i for i in p.pending_settlements if not i.settled and
                   i.announced_amount is None and i.kind.endswith("_CASH_SUB")]
        d.update(drawdown=draw,unconfirmed=len(pending),
                 reprice=sum(i.signed_value()-i.signed_value(p.last_marks) for i in pending))
        data[arm] = dict(daily=d,trades=now["trades"],stats=s.strategy.stats,opens=details(s,now["trades"]))
        s.strategy.session = s.strategy.feed = None
    return data


def block(base,days,dest):
    dates = [date.fromisoformat(day) for day in days]
    due = ph._calendar(CAL,dates)
    require(all(due(d,1)==n for d,n in zip(dates,dates[1:])),"dates")
    original = dest.parent/dr.SOURCE/"summary.json"
    require(sha(original)==dr.EXPECTED,"receipt")
    refs = json.loads(original.read_text())["days"]
    accounts = {k:ph.MultiAssetPortfolio(op.CAPITAL) for k in ARMS}
    prev = dict.fromkeys(ARMS,D(op.CAPITAL))
    high = prev.copy()
    result = {}
    for day in days:
        rows = run_day(base,day,accounts,prev,high,refs[day]["arms"]["base"])
        result[day] = rows
        print(day,[len(r["opens"]) for r in rows.values()],flush=True)
    ph.finish_block(result,accounts)
    for day,rows in result.items():
        for r in rows.values():
            del r["trades"]
        ph.save(dest,day,rows)


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"acct",workspace)
    gate = workspace/"outputs"/ph.SOURCE/"summary.json"
    require(json.loads((ROOT/"receipt.json").read_text())==dict(source=ph.SOURCE,digest=sha(gate)),"receipt")
    require(ph.verify_gate(gate)["metadata"]==train_gate.metadata(base),"metadata")
    days = sum(op.BLOCKS,())
    require(len(days)==len(set(days))==32 and all(d[:6] in ("202607","202608") for d in days),"dates")
    code = {str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ph.BT/"src/hft_platform/arb").glob("*.py")),
        ph.BT/"configs/runs/arb_159915.yaml",*sorted(ph.SUITE.glob("*.py")),*sorted((ROOT/"arbbench").glob("*.py"))]}
    record("acct","panel",days,run_id=tag,code=code,blocks=op.BLOCKS,protocol=sha(ROOT/PLAN))
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    with ProcessPoolExecutor(2,mp_context=get_context("spawn"),max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block,base,b,dest) for b in sorted(op.BLOCKS,key=len,reverse=True)]
        for job in as_completed(jobs):
            job.result()
    data = {d:json.loads((dest/(d+".json")).read_text()) for d in sorted(days)}
    ph.save(dest,"summary",dict(run_id=tag,code=code,source=dr.SOURCE,digest=dr.EXPECTED,trace=op.REF_SHA,
                               protocol=sha(ROOT/PLAN),days=data,arms=ARMS,blocks=op.BLOCKS,cut=CUT,wait=WAIT))
    (dest/"report.md").write_text("# Account diagnostics\n32 matched days.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"acct","account_run",pack))
