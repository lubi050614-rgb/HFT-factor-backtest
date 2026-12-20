"""Retry non-halt quarantines using a complete independent alternate day, without splicing."""
import argparse
import csv
import json
from pathlib import Path
import re
import os
import traceback
from zipfile import ZipFile,ZIP_DEFLATED
from backtest_review import history_admit as qa
from hft_platform.arb.pcf import infer_price_limit_ratio
from datetime import date
from backtest_review.history_admit import inv,ROOT,sha,require,put,INDEX


def pack(path,sources):
    qa.pack(path,"alternate")
    refs={}
    for tag in sources:
        require(re.fullmatch(r"hist202[456]_[a-f0-9]{12}",tag),"bad id")
        source=ROOT/"outputs"/tag/"summary.json"
        report=json.loads(source.read_text())
        require(report["plan"]["run_id"]==tag and report["plan"]["index"]==sha(INDEX),"manifest")
        refs[tag]=sha(source)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/history_alternate.py")
        z.writestr("primary.json",json.dumps(refs))


def candidates(report,index):
    result={}
    for day,r in report["days"].items():
        if r["pass"] or {"suspension","st_review"} & set(r["issues"]):
            continue
        source=index[day]
        key="v2" if r["partition"]==source["v1_path"] else "v1"
        if source[key]=={"v1":"files","v2":"footers"}[key]:
            result[day]=source[key+"_path"]
    return result


def diagnose(day,row,meta):
    """Re-read the unchanged source and preserve the exact failed check and clock."""
    path=inv.NAS/row["partition"]
    p=qa.PCFSnapshot.from_dict(meta["pcf"])
    targets={qa.ETF}|{c.symbol for c in p.components if c.shares}
    try:
        q,h=qa.read(path,"quote",targets)
        require(h==row["hashes"]["quote"],"unstable quotes")
        t,h=qa.read(path,"trade",{qa.ETF})
        require(h==row["hashes"]["trade"],"unstable prints")
        etf=q.filter(qa.pl.col("wind_code")==qa.ETF).sort("ts",maintain_order=True)
        del q
        metrics=qa.replay(day,etf,t,False)
        return dict(stage="repeat_pass_review",metrics=metrics)
    except ValueError as exc:
        frame=traceback.extract_tb(exc.__traceback__)[-1]
        stamp=None
        for f,n in traceback.walk_tb(exc.__traceback__):
            if f.f_code.co_name=="replay" and f.f_code.co_filename.endswith("replay_etf.py"):
                if "ts" in f.f_locals:
                    stamp=int(f.f_locals["ts"])
        return dict(stage=Path(frame.filename).name,line=frame.lineno,ts=stamp,error=str(exc)[:120])


def recheck_st(day,row,meta):
    # The historical stock status file takes precedence over today's metadata.
    # Reuse the stored PCF only when the engine derives the identical price band.
    p=qa.PCFSnapshot.from_dict(meta["pcf"])
    for code in row["st"]:
        sym=code+".SZ"
        actual=infer_price_limit_ratio(sym,special_type="ST",trade_date=date.fromisoformat(day))
        require(actual==p.component_map()[sym].limit_ratio,"requires separate price-limit metadata")
    out=qa.check_day(day,row["partition"],meta)
    require(out["issues"]==["st_review"] and out["hashes"]==row["hashes"],"ST day changed")
    source=inv.NAS/row["partition"]
    quotes,h=qa.read(source,"quote",{qa.ETF}|{c.symbol for c in p.components if c.shares})
    require(h==row["hashes"]["quote"],"quotes changed")
    quotes=quotes.filter(qa.pl.col("wind_code")==qa.ETF).sort("ts",maintain_order=True)
    trades,h=qa.read(source,"trade",{qa.ETF})
    require(h==row["hashes"]["trade"],"trades changed")
    try:
        out["morning"]=qa.replay(day,quotes,trades,False)
    except ValueError as e:
        out["exception"]=str(e)[:140]
        return out
    out.update(issues=[],st_verified=True)
    out["pass"]=True
    return out


def remote(tag,workspace):
    require(re.fullmatch("altqa_[a-f0-9]{12}",tag)
            and ROOT==Path.home()/"projects/ETFbacktest/.tmp_disk"/tag
            and os.path.ismount(inv.NAS) and workspace==inv.NAS/Path.home().name/"etf_workspace","isolation")
    dest=workspace/"outputs"/tag
    dest.mkdir()
    with INDEX.open(encoding="utf-8-sig") as f:
        index={r["day"]:r for r in csv.DictReader(f)}
    refs=json.loads((ROOT/"primary.json").read_text())
    exclude=inv.blocked()
    result={}
    diagnostic={}
    rechecked={}
    for ref,digest in refs.items():
        source=dest.parent/ref/"summary.json"
        require(sha(source)==digest,"source mismatch")
        root=json.loads(source.read_text())
        year=root["plan"]["year"]
        paths=candidates(root,index)
        retry=[d for d,r in root["days"].items() if "failed_check" in r["issues"] and "last_volume" in r]
        st=[d for d,r in root["days"].items() if r["issues"]==["st_review"]]
        if not paths and not retry and not st:continue
        full=qa.selected(year,exclude)
        todo={d:full[d] for d in set(paths)|set(retry)|set(st)}
        meta=qa.metadata(year,todo)
        for d in sorted(st):
            rechecked[d]=recheck_st(d,root["days"][d],meta[d])
            put(dest,d+"_st",rechecked[d])
            print(d,"ST",rechecked[d]["issues"],flush=True)
        for d in sorted(retry):
            diagnostic[d]=diagnose(d,root["days"][d],meta[d])
            print(d,diagnostic[d],flush=True)
        for d,p in sorted(paths.items()):
            require(p!=root["days"][d]["partition"] and p.endswith("/"+d),"alternate")
            row=qa.check_day(d,p,meta[d])
            require(row["hashes"].get("pcf_status")==root["days"][d]["hashes"].get("pcf_status"),"PCF changed")
            result[d]=row
            put(dest,d,row)
            print(d,row["issues"],flush=True)
    require(inv.blocked()==exclude,"locks changed")
    put(dest,"summary",dict(run_id=tag,role="historical_input_qa_only",code=sha(Path(__file__)),
                            checker=sha(Path(qa.__file__)),refs=refs,days=result,diagnostic=diagnostic,rechecked=rechecked))
    (dest/"report.md").write_text("# Whole-day alternate-source verification\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    parser.add_argument("--sources",nargs="+")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(inv.dispatch_job("etf-srv",None,"altqa","history_alternate",lambda p:pack(p,args.sources)))
