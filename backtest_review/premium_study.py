"""Dispatch and reconcile the 159915 multi-horizon premium experiment."""
import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import polars as pl
from arbbench.protocol import ROOT, BT, RESULT, dump, sha, record
from taskbench import premium as pm
from taskbench.frozen import digest
from taskbench.trial_register import register
from taskbench.mining_inputs import Access
from backtest_review import execution_study as study, mining_pilot as pilot, nas_check

TRAIN=tuple("202607"+d for d in "02 03 06 07 08 16 17 20 21 22 24 27 28 31".split())
TEST=tuple("202608"+d for d in "03 04 05 06 07 10 11 12 13 14 17 18 20 21 24 25 28 31".split())
PRIMARY="premflow_56312c85a280"
RECEIPT="56134aa6065f4bdda42025d35c77596a7a26f0afd5febefa1e9cd62978840621"
PLAN=dict(train=TRAIN,test=TEST,purpose="internal",symbol="159915.SZ",source=pilot.RECEIPT,
          primary="60s premium change, paired MSE of fast vs seconds, IC per day",
          target="1e4 * change in ETF mid / PCF basket mid including estimated cash",
          grid_seconds=30,features=pm.MODELS,horizons=pm.HORIZONS,ridge=pm.RIDGE,
          diagnostic="same predictions vs change after 6s, and two-sided subset",
          gate="60s lower pooled MSE, lower on majority of days and higher mean daily IC and late IC",
          stamp="strictly before t, max quote age 10s",coverage="flag visible <70%, require >=50 paired per day")


def pack(path):
    Access(ROOT/".bench-cache/features").check("search",TRAIN+TEST)
    record("premium_plan","panel",TRAIN+TEST,plan=digest(PLAN))
    pilot.pack(path,TRAIN+TEST)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        for f in (__file__,study.__file__,study.ev.__file__,pm.__file__):
            z.write(f,Path(f).relative_to(ROOT).as_posix())


def load(day,base,gate,access,stage):
    from taskbench import tasks as t
    from hft_platform import fast_engine as fe
    from hft_platform.data import ORDER, TRADE
    from hft_platform.arb.pcf import PCFSnapshot
    access.check(stage,[day])
    record("premium_day","panel",[day],purpose=stage)
    source=base/"arb_recover_1215/.bench-cache/arbbench/panel"/PLAN["symbol"]/day
    def checked(file):
        access.check(stage,[day])
        path=source/file
        if path.resolve(strict=True)!=path or sha(path)!=gate["sha256"][file]:
            raise ValueError("source changed "+file)
        return path
    if gate["status"]!="verified":
        raise ValueError("admission")
    pcf=PCFSnapshot.from_dict(json.loads(checked("pcf.json").read_text()))
    if pcf.etf_symbol!=PLAN["symbol"] or pcf.trade_date.replace("-","")!=day:
        raise ValueError("wrong PCF")
    tape=[]
    for table, cols in (("order",ORDER),("trade",TRADE)):
        frame=(pl.scan_parquet(checked(f"etf_{table}.parquet")).filter(pl.col("wind_code")==pcf.etf_symbol)
               .select(pl.col("ts").dt.timestamp("ns"),*cols).collect())
        tape.append({k:frame[k].to_numpy() for k in frame.columns})
    data=fe._encode(*tape,np.empty((0,2),np.int64))
    t.check_day(data,day)
    prints=(data.kind==1)&(data.trade_code==0)
    replay=gate["replay"]
    actual=frame.filter(pl.col("trade_code")=="0")
    if prints.sum()!=actual.height or data.volume[prints].sum()!=actual["volume"].sum():
        raise ValueError("full-day trade mismatch")
    start=t.midnight(day)
    path=checked("basket_quotes.parquet")
    # replay_etf.py uses the first morning quote through 11:30 (exclusive).
    morning=(pl.scan_parquet(path).filter(pl.col("wind_code")==pcf.etf_symbol)
             .select(pl.col("ts").dt.timestamp("ns")).filter(pl.col("ts").is_between(
                 start+34200*pm.SEC,start+41400*pm.SEC,closed="left")).collect())
    am=prints&(data.ts>=morning["ts"].min())&(data.ts<start+41400*pm.SEC)
    if (morning.height!=replay["snapshots"] or am.sum()!=replay["trades"] or
            data.volume[am].sum()!=replay["source_volume"]):
        raise ValueError("morning trade mismatch")
    q=(pl.scan_parquet(path).filter(pl.col("wind_code").is_in(list(pcf.component_map())))
       .select("wind_code",pl.col("ts").dt.timestamp("ns"),"bid_price_1","ask_price_1")
       .sort(["wind_code","ts"],maintain_order=True).collect())
    if not q.height or q["ts"].min()<start or q["ts"].max()>=start+86400*pm.SEC:
        raise ValueError("wrong quote dates")
    quotes={f["wind_code"][0]:(f["ts"].to_numpy(),f["bid_price_1"].fill_null(0).to_numpy().astype(float),
                              f["ask_price_1"].fill_null(0).to_numpy().astype(float))
            for f in q.partition_by("wind_code",maintain_order=True)}
    row,diag=pm.panel(data,quotes,pcf,start)
    diag.update(trades=int(prints.sum()),morning_trades=int(am.sum()),quotes=q.height,components=len(quotes),
                unknown_side=int((prints&(data.bs_flag==2)).sum()),source=digest(gate["sha256"]))
    diag["low_coverage"]=diag["visible"]<diag["grid"]*.7
    print(day,diag["visible"],diag["off_10ms"],flush=True)
    return row,diag


def summarize(daily):
    result={}
    for h in map(str,pm.HORIZONS):
        rows=[r[h] for r in daily.values()]
        n=sum(r["n"] for r in rows)
        total=sum(r["zero_mse"]*r["n"] for r in rows)
        models={}
        for name in pm.MODELS:
            def avg(k):
                values=[r["models"][name][k] for r in rows if r["models"][name][k] is not None]
                if k!="two_sided_ic" and len(values)!=len(rows):
                    raise ValueError("missing daily IC")
                return float(np.mean(values)) if values else None
            sse=sum(r["models"][name]["mse"]*r["n"] for r in rows)
            models[name]=dict(rmse=(sse/n)**.5,skill=1-sse/total,ic=avg("ic"),late_ic=avg("late_ic"),
                              two_sided_ic=avg("two_sided_ic"))
        pairs={}
        for a,b in (("book","price"),("seconds","book"),("fast","seconds"),("fast","price")):
            delta=[r["models"][b]["mse"]-r["models"][a]["mse"] for r in rows]
            base=models[b]
            v=models[a]
            gain=1-(v["rmse"]/base["rmse"])**2
            win=sum(x>0 for x in delta)
            pairs[a+"_vs_"+b]=dict(mse_reduction=gain,wins=win,
                gate=bool(h=="60" and gain>0 and win>len(rows)/2 and v["ic"]>base["ic"]
                          and v["late_ic"]>base["late_ic"]))
        result[h]=dict(n=n,two_sided=sum(r["two_sided"] for r in rows),zero_rmse=(total/n)**.5,
                       models=models,pairs=pairs)
    return result


def delayed(row):
    # Keep t inputs unchanged. No future value enters the design.
    return dict(row,y=row["y"]-row["first"][:,None])


def delayed_scores(row,pred):
    from hft_autofactor.eval.ic import _rankdata
    out={}
    for j,h in enumerate(pm.HORIZONS):
        ok=np.isfinite(row["y"][:,j])
        y=row["y"][ok,j]
        strict=~row["one"][ok,j]
        models={}
        for k,values in pred.items():
            p=values[ok,j]
            models[k]=dict(mse=float(np.mean((p-y)**2)),ic=pm.corr(_rankdata(p),_rankdata(y)),
                           strict_mse=float(np.mean((p[strict]-y[strict])**2)) if strict.any() else None)
        out[str(h)]=dict(n=len(y),two_sided=int(strict.sum()),zero_mse=float(np.mean(y*y)),models=models)
    return out


def late_summary(daily):
    summary={}
    for h in map(str,pm.HORIZONS):
        days=[r[h] for r in daily.values()]
        models={}
        for k in pm.MODELS:
            def pooled(count,metric):
                return sum(r[count]*(r["models"][k][metric] or 0) for r in days)/sum(r[count] for r in days)
            models[k]=dict(rmse=pooled("n","mse")**.5,strict_rmse=pooled("two_sided","strict_mse")**.5,
                           ic=float(np.mean([r["models"][k]["ic"] for r in days])))
        n=sum(r["n"] for r in days)
        summary[h]=dict(n=n,zero_rmse=(sum(r["n"]*r["zero_mse"] for r in days)/n)**.5,models=models)
    return summary


def remote(tag,workspace):
    base=Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"prem(flow|delay)_[0-9a-f]{12}",tag) or ROOT!=base/tag or
            not os.path.ismount("/mnt/nas") or workspace!=Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("requires isolated dispatch")
    receipt=workspace/"outputs"/pilot.SOURCE/"summary.json"
    if sha(receipt)!=pilot.RECEIPT:
        raise ValueError("admission changed")
    access=study.task_access(base,("pairedexec_15391a66444a","waitaudit_2f156720fe0e"))
    access.check("search",TRAIN)
    access.check("internal",TEST)
    gate=json.loads(receipt.read_text())["days"]
    if sorted(k for k,r in gate.items() if r["status"]=="verified")!=list(TRAIN+TEST):
        raise ValueError("training calendar changed")
    out=workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    plan=dict(**PLAN,bundle=sha(BT/".tmp_disk/probe.zip"),code=sha(Path(pm.__file__)))
    late=tag.startswith("premdelay_")
    if late:
        path=workspace/"outputs"/PRIMARY/"summary.json"
        if sha(path)!=RECEIPT:
            raise ValueError("missing original")
        parent=json.loads(path.read_text())
        if parent["plan"]["code"]!=plan["code"]:
            raise ValueError("changed features")
        plan.update(parent=RECEIPT,primary="exploratory refit, same horizons and inputs",
                    target="premium(t+h) minus premium(t+6s)",gate=None,diagnostic="two-sided MSE")
    dump(out/"plan.json",plan)
    spec=SimpleNamespace(plan=plan,folder=ROOT,role="premium_delayed" if late else "premium_change",train_days=TRAIN,
                         inner_days=(),test_days=TEST)
    journal=[]
    def log(event,**kw):
        journal.append(register(event,spec,**kw))
    diag,daily,decisions={},{},{}
    rules=len(pm.MODELS)*len(pm.HORIZONS)
    log("start",planned_slots=0)
    try:
        rows=[]
        for day in TRAIN:
            row,diag[day]=load(day,base,gate[day],access,"search")
            rows.append(delayed(row) if late else row)
        model=pm.fit(rows)
        dump(out/"frozen.json",model)
        key=digest(model)
        log("freeze",model=key,rules=rules)
        log("attempt",model=key,score_rules=rules)
        for day in TEST:
            row,diag[day]=load(day,base,gate[day],access,"internal")
            pred=pm.predict(model,row["x"])
            decisions[day]=digest(dict(clock=row["clock"].tolist(),**{k:v.tolist() for k,v in pred.items()}))
            if late:
                original=pm.predict(parent["model"],row["x"])
                old=digest(dict(clock=row["clock"].tolist(),**{k:v.tolist() for k,v in original.items()}))
                if old!=parent["report"]["decisions"][day]:
                    raise ValueError("original decisions changed")
                daily[day]=delayed_scores(delayed(row),pred)
            else:
                daily[day]=pm.score(row,pred)
        access.check("internal",TEST)
        if key!=digest(model) or key!=digest(json.loads((out/"frozen.json").read_text())):
            raise ValueError("model changed")
        if late and diag!=parent["report"]["diag"]:
            raise ValueError("different partitions")
        report=dict(daily=daily,decisions=decisions,diag=diag,
                    summary=late_summary(daily) if late else summarize(daily))
        log("score",model=key,report=digest(report))
    except Exception as exc:
        log("failed",error=type(exc).__name__)
        raise
    dump(out/"summary.json",dict(tag=tag,plan=plan,model=model,journal=journal,report=report))
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    (out/"report.md").write_text("# 159915 premium change\n\n"+json.dumps(report["summary"],indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    parser.add_argument("--delayed",action="store_true")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,Path(args.workspace))
    else:
        prefix="premdelay" if args.delayed else "premflow"
        print(nas_check.dispatch_job("etf-srv",None,prefix,"premium_study",pack))
