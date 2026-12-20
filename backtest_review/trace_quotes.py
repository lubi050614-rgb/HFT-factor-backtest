"""Verify the July 21 case against the last continuous quotes and the admission CLI."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import polars as pl
from arbbench.panel import ETF
from arbbench.protocol import ROOT,sha
from backtest_review import phase_run as phase, train_gate, nas_check, phase_stream
from backtest_review.pilot_input import require
from hft_platform.arb import feed
from hft_platform.data import DEPTH

DAYS = ("20260720","20260721")


def pack(path):
    phase.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/trace_quotes.py")


def last_quotes(path):
    df = phase_stream.frame(path, (*DEPTH,"pre_close","last_price","price"),["ts","wind_code"])
    sec = ((pl.col("ts")//10**9)+8*3600)%86400
    frame = df.filter((pl.col("wind_code")!=ETF) & (sec>=46800) & (sec<53820))
    result = {}
    for r in frame.group_by("wind_code").last().iter_rows(named=True):
        symbol,ts = r["wind_code"],r["ts"]
        bid,ask = (tuple(feed._level(r[p],r[q]) for p,q in zip(DEPTH[i:i+10],DEPTH[i+10:i+20])
                         if (r[p] or 0)>0 and (r[q] or 0)>0) for i in (0,20))
        b = feed.QuoteBook(symbol,ts,ts+phase_stream.MS,bid,ask,feed._price(r.get("last_price",r.get("price"))),
                           feed._price(r.get("pre_close")))
        result[symbol] = dict(exch_ts=ts,local_ts=b.local_ts,bid=b.best_bid,ask=b.best_ask,
                              last=b.last_price,mark=b.mark_price)
    require(len(result)==100,"Incomplete closing quotes")
    return result


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"casequote",workspace)
    path = workspace/"outputs"/phase.SOURCE/"summary.json"
    require(json.loads((ROOT/"receipt.json").read_text())["digest"]==sha(path),"Gate")
    gate = phase.verify_gate(path)
    require(gate["metadata"]==train_gate.metadata(base),"Metadata")
    known,_ = train_gate.recovery()
    data = {}
    for d in DAYS:
        root = train_gate.copy_day(base,d,known[d])
        data[d] = last_quotes(root/"basket_quotes.parquet")
    replay = train_gate.check_day(base,DAYS[-1],known[DAYS[-1]])["replay"]
    for k in ("bbo_checked","bbo_matched","trades","engine_trades","source_volume","engine_volume"):
        require(replay[k]==gate["days"][DAYS[-1]]["replay"][k],k)
    phase.save(dest,"summary",dict(run_id=tag,code=sha(Path(__file__)),quotes=data,replay=replay))
    (dest/"report.md").write_text("# July 21 case quote clock and CLI checks\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv",None,"casequote","trace_quotes",pack))
