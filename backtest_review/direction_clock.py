"""Exploratory, post-trigger timing check. End-of-batch is never an entry feature."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import polars as pl
from arbbench.panel import ETF
from arbbench.protocol import ROOT, RESULT, record, sha, guard
from backtest_review import opportunity_run as replay, nas_check, train_gate
from backtest_review.pilot_input import require

SOURCE = "opps_dee32a0b7a67"
EXPECTED = "2912cef8cd9fbe5ed3aa06b85a0dac6472fb125ab2b40270c33ead979e8f955a"


def pack(path):
    replay.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/direction_clock.py")


def inspect(frame,entry):
    i = entry["seq"]-1
    ts = entry["ts"]
    require(frame["seq"][i]==i+1 and frame["ts"][i]==ts,"opening clock")
    j = i
    while j+1<frame.height and frame["ts"][j+1]==ts:
        j+=1
    tail = frame.slice(i+1,j-i)
    p = "p_" if entry["direction"]=="PREMIUM" else "d_"
    field = "sub_qty" if p=="p_" else "short_qty"
    require(frame[p+field][i]==entry[field] and frame[p+"band"][i]=="above","wrong trigger")
    return dict(arb_id=entry["arb_id"],seq=i+1,ts=ts,side=entry["direction"],
                source=frame["source"][i],grid=(ts-1000000)%3000000000==0,
                after=j-i,stocks=sum(s!=ETF for s in tail["source"].to_list()),
                last_band=frame[p+"band"][j],initial=frame[p+field][i],last=frame[p+field][j],
                basket_age=frame["basket_age"][i],last_age=frame["basket_age"][j],
                end_deposit=frame["p_deposit"][j] if p=="p_" else None)


def read_day(folder,day,row):
    guard("panel",[day])
    path = folder/(day+"_market.parquet")
    require(sha(path)==row["files"]["market"]["sha"],"market hash")
    m = pl.read_parquet(path,parallel="none",low_memory=True,columns=[
        "seq","ts","source","basket_age","p_band","p_sub_qty","p_deposit","d_band","d_short_qty"])
    require(m.height==row["callbacks"] and m["ts"].is_sorted(),"clock")
    return {arm:[inspect(m,t) for t in account["opens"]] for arm,account in row["arms"].items()}


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"dirclock",workspace)
    folder = dest.parent/SOURCE
    path = folder/"summary.json"
    require(sha(path)==EXPECTED,"archive")
    data = json.loads(path.read_text())
    days = sum(replay.BLOCKS,())
    require(set(days)==set(data["days"]) and len(days)==32 and
            all(d[:6] in ("202607","202608") for d in days) and data["ref"]==replay.REF_SHA,"dates")
    record("direction_posthoc","panel",days,run_id=tag,ref=EXPECTED)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    result = {d:read_day(folder,d,data["days"][d]) for d in sorted(days)}
    replay.ph.save(dest,"summary",dict(run_id=tag,source=SOURCE,digest=EXPECTED,
                   days=result,code=sha(Path(__file__))))
    (dest/"report.md").write_text("# Same-timestamp analysis (post hoc only)\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"dirclock","direction_clock",pack))
