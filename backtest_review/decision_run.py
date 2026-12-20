"""Replay the decision-risk interface against frozen July/August evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import ROOT, RESULT, record, sha
from backtest_review import opportunity_run as op, phase_run as ph, nas_check, train_gate
from backtest_review.pilot_input import require

SOURCE = "opps_dee32a0b7a67"
EXPECTED = "2912cef8cd9fbe5ed3aa06b85a0dac6472fb125ab2b40270c33ead979e8f955a"


def pack(path):
    op.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        z.write(__file__, "backtest_review/decision_run.py")


def block(base, days, dest):
    arms = ("base","dynamic") if days in ph.BLOCKS else ("base",)
    accounts = {k:ph.MultiAssetPortfolio(op.CAPITAL) for k in arms}
    prev = dict.fromkeys(arms, Decimal(op.CAPITAL))
    trace = dest.parent/op.REFERENCE/"summary.json"
    original = dest.parent/SOURCE/"summary.json"
    require(sha(trace)==op.REF_SHA and sha(original)==EXPECTED, "prior receipts")
    frozen = json.loads(trace.read_text())["days"]
    baseline = json.loads(original.read_text())["days"]
    for day in days:
        folder = base/train_gate.ARCHIVE/op.STORE.relative_to(ROOT)/op.ETF/day
        require(not (folder/"substitution_confirmations.json").exists(), "review additional confirmations")
        with TemporaryDirectory(dir=ROOT) as scratch:
            row = op.run_day(base, day, accounts, prev, Path(scratch), frozen[day])
        prior = baseline[day]
        actual = json.loads(json.dumps(row, default=str))
        for key in ("callbacks","decisions","sides","files","arms"):
            require(actual[key]==prior[key], (day,key,"snapshot regression"))
        ph.save(dest,day,dict(callbacks=row["callbacks"], decisions=row["decisions"],
            hashes={k:v["sha"] for k,v in row["files"].items()},
            accounts={arm:dict(events=r["events"],orders_sha=r["orders_sha"],fills_sha=r["fills_sha"],
                              opens=len(r["opens"]),fills=r["daily"]["fills"]) for arm,r in row["arms"].items()}))
        print("Verified",day,row["decisions"],flush=True)


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"riskqa",workspace)
    gate = workspace/"outputs"/ph.SOURCE/"summary.json"
    require(json.loads((ROOT/"receipt.json").read_text())==dict(source=ph.SOURCE,digest=sha(gate)),"receipt")
    require(ph.verify_gate(gate)["metadata"]==train_gate.metadata(base),"metadata")
    days = sum(op.BLOCKS,())
    require(len(days)==len(set(days))==32 and all(d[:6] in ("202607","202608") for d in days),"dates")
    code = {str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ph.BT/"src/hft_platform/arb").glob("*.py")),
        ph.BT/"configs/runs/arb_159915.yaml",*sorted(ph.SUITE.glob("*.py")),*sorted((ROOT/"arbbench").glob("*.py"))]}
    record("decision_risk","panel",days,run_id=tag,code=code,blocks=op.BLOCKS)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    with ProcessPoolExecutor(2,mp_context=get_context("spawn"),max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block,base,b,dest) for b in sorted(op.BLOCKS,key=len,reverse=True)]
        for job in as_completed(jobs):
            job.result()
    data = {d:json.loads((dest/(d+".json")).read_text()) for d in sorted(days)}
    ph.save(dest,"summary",dict(run_id=tag,code=code,source=SOURCE,digest=EXPECTED,trace=op.REF_SHA,
                               archive_confirmation_files=0,days=data))
    (dest/"report.md").write_text("# Risk snapshot replay\n\nAll 32 days matched the prior archive.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"riskqa","decision_run",pack))
