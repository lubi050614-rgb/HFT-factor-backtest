"""Paired FIFO execution study. All input and evaluation dates are training-only."""
import argparse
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
from taskbench.mining_inputs import Access
from taskbench.trial_register import register
from backtest_review import mining_pilot as pilot, nas_check

TRAIN = tuple("202607"+d for d in ("16","17","20","21","22","24"))
BLOCKS = {"july":("20260728","20260731"),
          "aug_first":tuple("202608"+d for d in ("13","14","17","18","20","21")),
          "aug_last":tuple("202608"+d for d in ("24","25","28","31"))}
AUG = BLOCKS["aug_first"]+BLOCKS["aug_last"]
TEST = BLOCKS["july"]+AUG
SIZES = (10000,1000000)
OLD = {"select_bbc53afb9eb9":"80ca8d340936f235f7a73c5ad39637b6d878af4014b8d416ada7933d1e197bf1",
       "confirm_bc642a8c1979":"eb03fe60aa132bba925d8e994411704575580507eb4393207dcba497c2dbb73f"}
PLAN = dict(train=TRAIN, blocks=BLOCKS, purpose="internal", sizes=SIZES, primary="august",
            source=pilot.RECEIPT, variants=ev.VARIANTS, missing_vol="0 if no history",
            comparison="august all-task adjusted bp against always post and IOC; fill AUC and Brier",
            keep_if="better than both on adjusted bp and no more unfinished than IOC",
            execution=dict(ttl_s=1,entry_ms=2,penalty_bp=ev.PENALTY), ridge=ev.RIDGE, prior=OLD)


def pack(path):
    pilot.pack(path,TRAIN+TEST)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for file in (__file__,ev.__file__):
            z.write(file, Path(file).relative_to(ROOT).as_posix())


def supplement(day,tape,panel,visible,b,features,pairs):
    from taskbench import tasks as t
    ids=features["task_id"].to_list()
    if (not np.array_equal(t.midnight(day)+features["ts_ms"].to_numpy()*t.MS,visible)
            or not np.array_equal(pairs["decision_ns"].to_numpy(),visible+t.FEED)
            or not np.array_equal(features["l3_ask_qty"].to_numpy(),b[:,3])):
        raise ValueError("task visibility mismatch")
    x = (features.join(panel.select("ts_ms","rv_60s",ev.ACTIVITY),on="ts_ms",how="left",
                       validate="1:1",maintain_order="left")
         .with_columns(date=pl.lit(day),log_ask=np.log1p(b[:,3]),log_bid=np.log1p(b[:,2]),
                       rv_60s=pl.col("rv_60s").fill_nan(0.).fill_null(0.),**ev.recent(tape,visible,b))
         .select(ev.FEATURES))
    if not np.isfinite(x.select(*ev.BASE,ev.ACTIVITY).to_numpy()).all():
        raise ValueError("invalid visible feature")
    dest=ROOT/"paired"/day
    dest.mkdir(parents=True)
    x.write_parquet(dest/"decision.parquet")
    large,_=t.labels(tape,visible+t.FEED,b[:,:2].astype(np.int64),t.CAPACITY,ids)
    if not np.array_equal(pairs["maker_qty"].to_numpy(),np.minimum(large["maker_qty"].to_numpy(),SIZES[0])):
        raise ValueError("non-monotone FIFO fill by size")
    for size,tab in zip(SIZES,(pairs,large),strict=True):
        y=(tab.with_columns(date=pl.lit(day),ts_ms=features["ts_ms"]).select(ev.LABELS))
        ev.validate(x,y)
        if y["target_qty"][0]!=size:
            raise ValueError("wrong size")
        y.write_parquet(dest/f"{size}.parquet")
    return x,large


def task_access(base, other=()):
    extra=[base/r/"hft-autofactor/.local_out/explore/holdout_locks.jsonl"
           for r in ("arb_june_1215","arb_sep_1215","arb_recover_1215","arb_1215_1706",*OLD,*other)]
    for root in (Path.home()/"projects/hft-autofactor",Path.home()/"projects/ETF/hft-autofactor"):
        extra.extend(p for p in root.glob(".local_out*/explore/holdout_locks.jsonl")
                     if "daily" not in p.parent.parent.name)
    return Access(ROOT/"features",tuple(extra))


def remote(tag,workspace):
    base=Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"pairedexec_[0-9a-f]{12}",tag) or ROOT!=base/tag or
            not os.path.ismount("/mnt/nas") or workspace!=Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("requires isolated dispatch")
    receipt=workspace/"outputs"/pilot.SOURCE/"summary.json"
    if sha(receipt)!=pilot.RECEIPT:
        raise ValueError("different admission")
    gate=json.loads(receipt.read_text())["days"]
    access=task_access(base)
    access.check("search",TRAIN)
    access.check("internal",TEST)
    prior={}
    for run,expected in OLD.items():
        filename=workspace/"outputs"/run/"summary.json"
        if sha(filename)!=expected:
            raise ValueError("changed prior archive")
        prior.update({r["date"]:r for r in json.loads(filename.read_text())["tasks"]})
    out=workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    plan=dict(**PLAN,bundle=sha(BT/".tmp_disk/probe.zip"),code=sha(Path(ev.__file__)))
    dump(out/"plan.json",plan)
    study=SimpleNamespace(plan=plan,folder=ROOT,role="execution_value",train_days=TRAIN,
                          inner_days=(),test_days=TEST)
    journal=[]
    def log(event,**fields):
        journal.append(register(event,study,**fields))
    files,panels,tasks,models,scores={},{},{},{},{}
    def load(days,size,purpose):
        def part(d,name):
            access.check(purpose,[d])
            path=ROOT/"paired"/d/name
            if sha(path)!=files[d][name]:
                raise ValueError("changed paired partition")
            access.check(purpose,[d])
            return pl.read_parquet(path)
        return tuple(pl.concat([part(d,n) for d in days]) for n in ("decision.parquet",f"{size}.parquet"))

    log("start",planned_slots=0)
    stage="search"
    try:
        for days,stage in ((TRAIN,"search"),(TEST,"internal")):
            access.check(stage,days)
            if stage=="internal":
                log("attempt",model=digest(models),score_rules=len(SIZES)*len(ev.VARIANTS))
            record("paired_execution", "panel", days, purpose=stage, plan=digest(plan))
            for day in days:
                panels[day],t=pilot.build(day,base,gate[day],access,stage,supplement=supplement)
                if t!=prior[day]:
                    raise ValueError("small-task replay differs from previous archive "+day)
                tasks[day]=t["valid"]
                files[day]={p.name:sha(p) for p in (ROOT/"paired"/day).glob("*.parquet")}
            if stage=="search":
                for qty in SIZES:
                    models[str(qty)]=ev.fit(*load(TRAIN,qty,stage))
                dump(out/"frozen.json",models)
                log("freeze",model=digest(models),rules=len(SIZES)*len(ev.VARIANTS))
                print("Frozen",digest(models),flush=True)
        if digest(models)!=digest(json.loads((out/"frozen.json").read_text())):
            raise ValueError("freeze changed")
        for qty in SIZES:
            x,y=load(TEST,qty,"internal")
            def evaluate(days):
                access.check("internal",days)
                return ev.metrics(models[str(qty)],x.filter(pl.col("date").is_in(days)),
                                  y.filter(pl.col("date").is_in(days)))
            scores[str(qty)] = dict(august=evaluate(AUG), blocks={k:evaluate(ds) for k,ds in BLOCKS.items()},
                                   daily={d:evaluate([d]) for d in TEST})
        access.check("search",TRAIN)
        access.check("internal",TEST)
        log("score",model=digest(models),report=digest(scores))
    except Exception as exc:
        log("failed",stage=stage,error=type(exc).__name__)
        raise
    result=dict(tag=tag,plan=plan,panels=panels,tasks=tasks,files=files,models=models,scores=scores,journal=journal)
    dump(out/"summary.json",result)
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    lines=["# 159915 训练区双规模执行诊断",""]
    for size,row in scores.items():
        for key,data in row["august"]["policy"].items():
            lines.append(f"- {size} {key}  {data['adjusted_bp']:.6f} bp, {data['unfinished']} 个未完成任务")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,Path(args.workspace))
    else:
        print(nas_check.dispatch_job("etf-srv",None,"pairedexec","execution_study",pack))
