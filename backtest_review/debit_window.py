"""Exploratory, single change to discount entry on the complete July pilot window."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal as D
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.panel import CAL, ETF
from arbbench.protocol import ROOT, sha
from backtest_review import crossday, discount_probe, exit_budget, nas_check, pilot_input
from backtest_review import replay_stages, train_budget as pilot, train_gate
from backtest_review.pilot_input import require
from hft_platform.arb import MultiAssetPortfolio
from hft_platform.arb.analytics import _analyze
from hft_platform.arb.runner import _calendar
from hft_platform.arb.strategy import _limit

DAYS = pilot.WINDOWS[0]


class DebitEntry(exit_budget.EntryCheck):
    def __init__(self, risk, **options):
        super().__init__("original",risk,False,**options)
        self.debit = discount_probe.AskDebit()

    def _open(self, ctx, book, premium, threshold):
        if not premium:
            limit = _limit(book,True,True,self.sweep_slippage_ticks)
            qty = self.debit.remaining(book,limit)
            if qty < self._shares:
                self.blocked["depth"] += 1
                self.first_block.setdefault("depth", dict(ts=ctx.now, forecast=qty, limit=limit,
                                                        power=ctx.portfolio.buying_power))
                return None
        return super()._open(ctx,book,premium,threshold)

    def on_order_event(self, ctx, event):
        if (event.symbol == ETF and event.side == "BUY"
                and event.status in ("PARTIAL_FILL","FILLED")):
            self.debit.reported([event])
        return super().on_order_event(ctx,event)


class DebitSession(exit_budget.BudgetSession):
    def _callback(self, method, *args):
        # Consume every locally delivered ETF book, including non-signal updates
        # skipped by PanelReplay. Never inspect exchange-side order balances here.
        if method == self.strategy.on_market and args[0].symbol == ETF:
            self.strategy.debit.observe(args[0].payload)
        return super()._callback(method,*args)


class Experiment(exit_budget.Experiment):
    modes = {"debit":"residual"}
    session = DebitSession

    def strategy(self, key, risk, options):
        require(key=="debit" and risk.max_unhedged_notional == 5000000, "Configuration drift")
        return DebitEntry(risk,**options)


def pack(path, source):
    pilot_input.pack(path,source,"debit_window",replay=DAYS,baseline="residual",
                     discount="reported fills by price clipped by local asks, full unit required")
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        name = "backtest_review/discount_probe.py"
        z.write(ROOT/name,name)


def remote(tag, workspace):
    base,dest = train_gate.start(tag,"debit",workspace)
    meta,data,gate = pilot_input.verified(workspace)
    require(gate["metadata"] == train_gate.metadata(base),"Metadata drift")
    for name,digest in data["code"].items():
        if name != "backtest_review/exit_budget.py":
            require(sha(ROOT/name)==digest, ("Changed code",name))
    known,_ = train_gate.recovery()
    dates = [date.fromisoformat(day) for day in DAYS]
    due = _calendar(CAL,dates)
    require(all(due(d,1)==n for d,n in zip(dates,dates[1:])), "Discontinuous window")
    start = monotonic()
    portfolio = MultiAssetPortfolio(pilot.CAPITAL)
    daily,logs = [],[]
    result = dict(meta,run_id=tag,days={},code={f:sha(ROOT/"backtest_review"/(f+".py"))
                  for f in ("debit_window","discount_probe","exit_budget")})
    for day in DAYS:
        train_gate.copy_day(base,day,known[day])
        before = portfolio
        with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
            accounts, journal, rows, hashes, diag = worker.submit(
                replay_stages.run_day, day, {"debit":before}, {"debit":daily}, start,
                experiment=Experiment(known[day])).result()
        require(all(known[day]["sha256"][k]==v for k,v in hashes.items()),"Feed drift")
        portfolio, r, details = accounts["debit"], rows["debit"], diag["debit"]
        orders, fills, events, triggers = journal["debit"]
        trades = _analyze(orders,fills,events,ETF,portfolio,portfolio.last_marks,D(0),triggers)
        require(len(trades)==r["rounds"] and not r["shortfall"] and not r["stale_marks"],"Integrity")
        details["parts"] = crossday.attribute(before,portfolio,trades,r["pnl"])
        details["trades"] = trades
        result["days"][day] = dict(daily=r,diagnostics=details)
        daily.append(r)
        logs.append(journal["debit"])
    net = sum(t["net_pnl"] for o,f,e,m in logs for t in _analyze(
        o,f,e,ETF,portfolio,portfolio.last_marks,D(0),m))
    require(net==daily[-1]["equity"]-pilot.CAPITAL, "Window drift")
    result.update(pnl=net,delta=daily[-1]["equity"]-D(data["days"][DAYS[-1]]["daily"]["residual"]["equity"]))
    (dest/"summary.json").write_text(json.dumps(result,default=str,indent=2))
    (dest/"report.md").write_text(f"# July exploratory window\n\nRelative P&L {result['delta']}\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote",help=argparse.SUPPRESS)
    parser.add_argument("--workspace",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    elif args.source:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"debit","debit_window",
                                            lambda p:pack(p,args.source))
        data = json.loads((folder/"summary.json").read_text())
        require(data["run_id"]==tag and data["source"]==args.source and set(data["days"])==set(DAYS),
                "Window mismatch")
        print("July",data["pnl"],"delta",data["delta"])
    else:
        parser.error("Supply --source budget_<run ID>")
