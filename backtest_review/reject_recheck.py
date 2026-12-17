"""Repeat the full August prefix to verify rejection batching and clock-only dispatch."""
import argparse
import json
from pathlib import Path

from arbbench.protocol import ROOT, sha
from backtest_review.pilot_input import require
from backtest_review import pilot_input, nas_check, train_budget as pilot, train_gate

DAYS = pilot.WINDOWS[1][:3]


def pack(path, source):
    pilot_input.pack(path,source,"reject_recheck",replay=DAYS)


def compare(rows, old):
    out = []
    require(set(rows)==set(DAYS), "Missing day")
    for day in DAYS:
        orig, test = old[day], rows[day]
        require(test["daily"] == orig["daily"], ("Daily account drift",day))
        for arm in pilot.ARMS:
            diag = test["diagnostics"][arm].copy()
            groups = diag.pop("sell_batches")
            fast = diag.pop("clock_only")
            if day == DAYS[-1]:
                require(diag.pop("reconciled_window") is not None, "Prefix ledger")
            require(diag == orig["diagnostics"][arm], ("Round or trigger drift",day,arm))
            total = sum(g["rejected_orders"] for g in groups.values())
            count = sum(g["count"] for g in groups.values())
            expected = orig["daily"][arm]["order_rejections"].get("max_unhedged_notional",0)
            require(total == expected and fast == total-count, ("Rejection drift",day,arm))
            out.append(dict(day=day,arm=arm,batches=count,legs=total,clock_only=fast,groups=groups))
    return out


def remote(tag, workspace):
    base,dest = train_gate.start(tag,"reject",workspace)
    meta,data,gate = pilot_input.verified(workspace)
    require(gate["metadata"]==train_gate.metadata(base),"Metadata drift")
    for name,digest in data["code"].items():
        if name != "backtest_review/exit_budget.py":
            require(sha(ROOT/name)==digest, ("Changed code",name))
    known,_ = train_gate.recovery()
    replay = {}
    pilot.run_window(base,DAYS,known,replay,lambda:None)
    rows = compare(json.loads(json.dumps(replay,default=str)),data["days"])
    out = dict(meta, run_id=tag, rows=rows, code=sha(ROOT/"backtest_review/exit_budget.py"))
    (dest/"summary.json").write_text(json.dumps(out,indent=2))
    (dest/"report.md").write_text("# Rejection counts\n\nAccount and round comparisons passed.\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    elif args.source:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"reject","reject_recheck",
                                            lambda p:pack(p,args.source))
        data = json.loads((folder/"summary.json").read_text())
        require(data["run_id"]==tag and data["source"]==args.source,"Recheck mismatch")
        print(data["rows"])
    else:
        parser.error("Supply --source budget_<run ID>")
