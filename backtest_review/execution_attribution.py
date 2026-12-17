"""Post-study attribution. Replay identical decisions, replacing post with wait-only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import polars as pl
from arbbench.protocol import BT, ROOT, RESULT, dump, sha, record
from taskbench import execution_value as ev
from taskbench.frozen import digest
from taskbench.trial_register import register
from backtest_review import execution_study as study, mining_pilot as pilot, nas_check

PARENT = "pairedexec_15391a66444a"
RECEIPT = "0c4557cc9566055938d9e8afe5a4f2d6e8b0062e8c891aec90050e0ddc7da103"
CUTS = (52.93333333333333, 105.8)


def pack(path):
    study.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__, Path(__file__).relative_to(ROOT).as_posix())


def attribution(frame,size):
    def arr(name):
        return frame[name].to_numpy()
    n = len(frame)
    base,post,wait = map(arr, ("base_left","policy_left","wait_left"))
    if not n or not np.all((wait>=0)&(wait<=size)):
        raise ValueError("bad wait-only outcomes")
    move,hit,reject = arr("move5"),arr("maker_qty")>0,arr("reject")
    if (hit & reject).any():
        raise ValueError("rejected order filled")
    wait_bp = arr("wait_delta_bp")-ev.PENALTY*(wait-base)/size
    post_bp = arr("delta_bp")-ev.PENALTY*(post-base)/size
    extra = post_bp-wait_bp

    def split(use):
        def risk(left):
            delta = np.where(use,left-base,0)
            return dict(new_misses=int(((base==0)&(delta>0)).sum()),
                        rescued=int(((base>0)&(base+delta==0)).sum()),
                        worse_qty=int(delta[delta>0].sum()), saved_qty=int(-delta[delta<0].sum()),
                        half_or_more=int(((base+delta)*2>=size).sum()),
                        unfinished=int(((base+delta)>0).sum()), remaining=int((base+delta).sum()))
        def contribution(mask,values=extra):
            return float(values[mask & use].sum()/n)
        return dict(post=risk(post), wait=risk(wait), posted=int(use.sum()),
                    wait_adjusted_bp=contribution(use,wait_bp),
                    post_adjusted_bp=contribution(use,post_bp),
                    extra_bp=contribution(use), fill_bp=contribution(hit),
                    reject_bp=contribution(reject), miss_bp=contribution(~(reject|hit)))
    def band(mask):
        mark = mask & hit & np.isfinite(move)
        return dict(tasks=int(mask.sum()), filled=int((mask&hit).sum()),
                    maker_qty=int(arr("maker_qty")[mask].sum()), move5_n=int(mark.sum()),
                    move5_bp=float(move[mark].mean()) if mark.any() else None,
                    adjusted_bp=float(post_bp[mask].mean()) if mask.any() else None,
                    wait_adjusted_bp=float(wait_bp[mask].mean()) if mask.any() else None)
    rate = arr(ev.ACTIVITY)
    u,v = arr("control_post"),arr("activity_post")
    return dict(actions=dict(always=split(np.ones(n,bool)),control=split(u),activity=split(v)),
                bands=dict(low=band(rate<=CUTS[0]),middle=band((rate>CUTS[0])&(rate<CUTS[1])),
                           high=band(rate>=CUTS[1])),
                switches=dict(added=band(v&~u),removed=band(u&~v)))


def remote(tag,workspace):
    base=Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"waitaudit_[0-9a-f]{12}",tag) or ROOT!=base/tag or
            not os.path.ismount("/mnt/nas") or workspace!=Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("requires isolated dispatch")
    access=study.task_access(base,(PARENT,))
    access.check("search",study.TRAIN+study.TEST)
    def read(run,expected):
        path=workspace/"outputs"/run/"summary.json"
        if sha(path)!=expected:
            raise ValueError("changed input archive")
        return json.loads(path.read_text())
    source=read(PARENT,RECEIPT)
    gate=read(pilot.SOURCE,pilot.RECEIPT)["days"]
    if sha(Path(ev.__file__))!=source["plan"]["code"]:
        raise ValueError("model code changed")
    plan=dict(parent=RECEIPT,purpose="internal",model=digest(source["models"]),cuts=CUTS,
              dates=study.AUG,bundle=sha(BT/".tmp_disk/probe.zip"),action="replace each post with delayed IOC")
    out=workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    dump(out/"plan.json",plan)
    spec=SimpleNamespace(plan=plan,folder=ROOT,role="wait_attribution",train_days=study.TRAIN,
                         inner_days=(),test_days=study.AUG)
    journal=[]
    def log(event,**fields):
        journal.append(register(event,spec,**fields))
    rows={str(size):[] for size in study.SIZES}
    checks={}
    def collect(day,tape,panel,visible,b,features,pairs):
        x,large=study.supplement(day,tape,panel,visible,b,features,pairs)
        files={p.name:sha(p) for p in (ROOT/"paired"/day).glob("*.parquet")}
        if files!=source["files"][day]:
            raise ValueError("paired files changed "+day)
        checks[day]={}
        for key,y in zip(rows,(pairs,large),strict=True):
            decision=ev.decide(source["models"][key],x)
            check=sha256(decision.write_csv().encode()).hexdigest()
            if check!=source["scores"][key]["daily"][day]["decision_hash"]:
                raise ValueError("different frozen decision "+day)
            checks[day][key]=check
            rows[key].append(y.select("wait_left","base_left","policy_left","maker_qty","move5",
                "delta_bp","wait_delta_bp",reject=pl.col("gtx_cross")|~pl.col("arrival_valid"))
                .hstack([x[ev.ACTIVITY],decision["control_post"],decision["activity_post"]]))
    log("start",planned_slots=0)
    try:
        log("freeze",model=plan["model"],rules=6)
        log("attempt",model=plan["model"],score_rules=6)
        record("wait_attribution","panel",study.AUG,plan=digest(plan))
        for day in study.AUG:
            replay,_=pilot.build(day,base,gate[day],access,"internal",supplement=collect)
            if replay!=source["panels"][day]:
                raise ValueError("replay changed "+day)
        access.check("internal",study.AUG)
        results={k:dict(august=attribution(pl.concat(v),int(k)),
                        daily={day:attribution(df,int(k)) for day,df in zip(study.AUG,v,strict=True)})
                 for k,v in rows.items()}
        log("score",model=plan["model"],report=digest(results))
    except Exception as exc:
        log("failed",error=type(exc).__name__)
        raise
    dump(out/"summary.json",dict(tag=tag,plan=plan,results=results,checks=checks,journal=journal))
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    (out/"report.md").write_text("# Frozen wait-only attribution\n\n"+json.dumps(
        {k:r["august"] for k,r in results.items()},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,Path(args.workspace))
    else:
        print(nas_check.dispatch_job("etf-srv",None,"waitaudit","execution_attribution",pack))
