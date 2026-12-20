"""Read-only end-of-day observations on the frozen training blocks."""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal as D
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

from arbbench.panel import ETF
from arbbench.protocol import ROOT, RESULT, record, sha
from backtest_review import phase_run as phase, train_gate, nas_check
from backtest_review.pilot_input import require
from hft_platform.arb import MultiAssetPortfolio

BLOCKS = phase.BLOCKS + phase.pilot.WINDOWS
CAPITAL = phase.pilot.CAPITAL


def pack(path):
    phase.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        z.write(__file__, "backtest_review/trace_run.py")


def observe(arm, s, row):
    p = s.portfolio
    by_round = defaultdict(Counter)
    for f in s.trades_log:
        sign = 1 if f["side"] == "BUY" else -1
        by_round[f["tag"].partition(":")[0]][f["symbol"]] += sign*f["qty"]
    for e in s.cr_events_log:
        if e.status == "ACCEPTED":
            inv = by_round[e.tag.partition(":")[0]]
            factor = 1 if e.direction == "CREATE" else -1
            inv[ETF] += factor*e.etf_shares
            for symbol, qty in e.physical_deliveries.items():
                inv[symbol] -= factor*qty
    for t in row["trades"]:
        t["lots"] = {k:v for k,v in by_round[t["arb_id"]].items() if v}
    row["items"] = [vars(i) for i in p.pending_settlements]
    row["held"] = {k:b.total() for k,b in p.positions.items() if b.total()}
    row["cash"] = p.total_cash()
    row["available"] = p.cash_available
    row["marks"] = p.last_marks
    row["fresh"] = sorted(s.market.marks())
    row["timestamps"] = {k:b.exch_ts for k,b in s.market.books.items()}
    row["ledger"] = p.cash_ledger


def block(base, days, dest):
    arms = ("base","dynamic") if days in phase.BLOCKS else ("base",)
    accounts = {a:MultiAssetPortfolio(CAPITAL) for a in arms}
    prev = dict.fromkeys(arms, D(CAPITAL))
    for day in days:
        start = monotonic()
        accounts, rows = phase.run_day(base,day,accounts,prev,False,observer=observe)
        prev = {a:r["daily"]["equity"] for a,r in rows.items()}
        phase.save(dest,day,rows)
        print(day, round(monotonic()-start,1), prev, flush=True)
    return days[0]


def remote(tag, workspace):
    base,dest = train_gate.start(tag,"trace",workspace)
    path = workspace/"outputs"/phase.SOURCE/"summary.json"
    receipt = json.loads((ROOT/"receipt.json").read_text())
    require(receipt == dict(source=phase.SOURCE,digest=sha(path)), "Gate receipt")
    require(phase.verify_gate(path)["metadata"] == train_gate.metadata(base), "Metadata")
    days = sum(BLOCKS, ())
    files = [*sorted((phase.BT/"src/hft_platform/arb").glob("*.py")),
             phase.BT/"configs/runs/arb_159915.yaml",
             *sorted(phase.SUITE.glob("*.py")), *sorted((ROOT/"arbbench").glob("*.py"))]
    code = {str(p.relative_to(ROOT)):sha(p) for p in files}
    record("trace_rounds","panel",days,run_id=tag,code=code,blocks=BLOCKS)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block,base,b,dest) for b in (BLOCKS[0], *sorted(BLOCKS[1:],key=len,reverse=True))]
        for job in as_completed(jobs):
            print("Closed",job.result(),flush=True)
    data = {d:json.loads((dest/(d+".json")).read_text()) for d in days}
    phase.save(dest,"summary",dict(run_id=tag,receipt=receipt,code=code,blocks=BLOCKS,days=data))
    (dest/"report.md").write_text("# Round ledger replay\n\nVerify against archived accounts before use.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args = parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"trace","trace_run",pack))
