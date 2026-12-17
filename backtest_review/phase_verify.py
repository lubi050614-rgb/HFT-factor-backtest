"""Repeat the ETF CLI on each admitted day and independently replay a fresh block start."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D
import json
from multiprocessing import get_context
from pathlib import Path
import re
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.panel import ETF
from arbbench.protocol import ROOT, record, sha
from backtest_review import (debit_window, discount_probe, exit_budget, nas_check, phase_run,
                             replay_stages, train_gate)
from backtest_review.pilot_input import require
from hft_platform.arb import MultiAssetPortfolio

CONTROL = "20260828"  # fresh account, no prior-day simulation needed
ARMS = ("base","debit")


class Standard(exit_budget.Experiment):
    modes = dict.fromkeys(ARMS,"residual")
    session = debit_window.DebitSession

    def strategy(self,key,risk,options):
        if key=="debit":
            return debit_window.DebitEntry(risk,**options)
        st = exit_budget.EntryCheck("original",risk,False,**options)
        st.debit = discount_probe.AskDebit()  # observed for interface compatibility only
        return st


def pack(path,source):
    require(re.fullmatch("phase_[0-9a-f]{12}",source),"Bad phase ID")
    record("phase_verify","panel",phase_run.DAYS,source=source,control=CONTROL)
    phase_run.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for module in ("phase_verify","debit_window"):
            name = f"backtest_review/{module}.py"
            z.write(ROOT/name,name)
        z.writestr("verify.json",json.dumps(dict(source=source,digest=sha(ROOT/"outputs"/source/"summary.json"))))


def compare(known,original):
    from hft_platform.arb.analytics import _analyze
    accounts = {k:MultiAssetPortfolio(phase_run.pilot.CAPITAL) for k in ARMS}
    accounts,journal,rows,_,_ = replay_stages.run_day(CONTROL,accounts,{k:[] for k in ARMS},
        monotonic(),experiment=Standard(known))
    result = {}
    for arm in ARMS:
        orders,fills,events,meta = journal[arm]
        p = accounts[arm]
        trips = _analyze(orders,fills,events,ETF,p,p.last_marks,D(0),meta)
        expected = original[arm]
        for k in ("pnl","equity","orders","fills","cr","rounds","peak_net","peak_gross","cash_peak",
                  "buying_power","pending","unannounced","pending_delta","holdings"):
            require(D(rows[arm][k])==D(expected["daily"][k]),("Account mismatch",arm,k))
        for a,b in zip(trips,expected["trades"],strict=True):
            for k,v in a.items():
                require(v==(D(b[k]) if isinstance(v,D) else b[k]),("Round drift",arm,k))
        result[arm] = dict(rounds=len(trips),pnl=rows[arm]["pnl"],fills=len(fills))
    return result


def cli(base,day,known):
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from arbbench.protocol import BT
    folder = train_gate.copy_day(base,day,known)
    with TemporaryDirectory(dir=BT/".tmp_disk") as tmp:
        for alias,src in (("quote","basket_quotes"),("trade","etf_trade")):
            (Path(tmp)/(alias+".parquet")).symlink_to(folder/(src+".parquet"))
        cmd = [sys.executable,"-B",str(BT/"replay_etf.py"),tmp,"--date",day,"--symbol",ETF]
        return json.loads(subprocess.check_output(cmd,text=True))


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"recheck",workspace)
    meta = json.loads((ROOT/"verify.json").read_text())
    path = workspace/"outputs"/meta["source"]/"summary.json"
    require(sha(path)==meta["digest"],"Phase drift")
    data = json.loads(path.read_text())
    require(data["run_id"]==meta["source"] and set(data["days"])==set(phase_run.DAYS),"Dates")
    receipt = workspace/"outputs"/phase_run.SOURCE/"summary.json"
    require(sha(receipt)==data["receipt"]["digest"],"Admission drift")
    gate = phase_run.verify_gate(receipt)
    require(gate["metadata"]==train_gate.metadata(base),"Metadata")
    for k,v in data["code"].items():
        require(sha(ROOT/k)==v,("Code drift",k))
    known,_ = train_gate.recovery()
    reports = {}
    ctx = get_context("spawn")
    with ProcessPoolExecutor(2,mp_context=ctx) as pool:
        tasks = {d:pool.submit(cli,base,d,known[d]) for d in phase_run.DAYS}
        for d,t in tasks.items():
            got = t.result()
            require(gate["days"][d]["replay"]==got,("Replay changed",d))
            reports[d] = got
            print(d,got["bbo_matched"],got["trades"],got["source_volume"],flush=True)
    control = compare(known[CONTROL],data["days"][CONTROL])
    out = dict(meta,run_id=tag,control_day=CONTROL,control=control,replay=reports)
    (dest/"summary.json").write_text(json.dumps(out,default=str,indent=2))
    (dest/"report.md").write_text("# Verification\n\nAll CLI checks and control accounts passed.\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote",help=argparse.SUPPRESS)
    parser.add_argument("--workspace",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    elif args.source:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"recheck","phase_verify",
                                            lambda path:pack(path,args.source))
        data = json.loads((folder/"summary.json").read_text())
        require(data["run_id"]==tag and data["source"]==args.source,"Mismatched verification")
        print(data["control"])
    else:
        parser.error("Supply --source phase_<run ID>")
