"""Read back the two NAS Parquet files per day. Return episode summaries, never quotes."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import polars as pl
from arbbench.protocol import ROOT, guard, record, sha, RESULT
from backtest_review import opportunity_run as replay, train_gate, nas_check
from backtest_review.pilot_input import require


def pack(path,source):
    replay.pack(path)
    summary = ROOT/"outputs"/source/"summary.json"
    data = json.loads(summary.read_text())
    require(data["run_id"]==source and data["ref"]==replay.REF_SHA,"receipt")
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/opportunity_check.py")
        z.writestr("opps_ref.json",json.dumps(dict(source=source,digest=sha(summary))))


def verify_side(m,actions,prefix,name,book,arms):
    p = prefix+"_"
    pick = ["band","episode","depth","etf_qty","basket","edge","immediate","short_qty",
            "sub_qty","new_sub","deposit"]
    side = m.select("seq","ts","etf_age","basket_age",*[pl.col(p+k).alias(k) for k in pick])
    ok = pl.col("band")=="above"
    require(side.select((ok==(pl.col("episode")>0)).all()).item(),"band vs episode")
    expected = (ok & (~ok.shift().fill_null(False) | (pl.col("ts").diff()>10**10))).cast(pl.Int64).cum_sum()
    require(side.select((~ok | (pl.col("episode")==expected)).all()).item(),"not contiguous")
    x = side.filter(ok)
    require(x.height==book["updates"] and x["episode"].n_unique()==book["episodes"],"counts")
    if x.height:
        require(x.select(pl.all_horizontal(
            pl.col("etf_age").is_between(0,10**10),pl.col("basket_age").is_between(0,10**10),
            pl.col("etf_qty")==1000000,pl.col("depth")>=1000000,pl.col("basket")>0,
            pl.col("edge")*10000+1e-5>=pl.col("basket"),pl.col("immediate")<=pl.col("edge")+1e-7
        ).fill_null(False).all()).item(),"invalid quote at admission")
    result = []
    for arm,account in arms.items():
        a = actions.filter((pl.col("direction")==name)&(pl.col("arm")==arm))
        require(a.select("seq","ts","episode").equals(x.select("seq","ts","episode")),"decision keys")
        require(Counter(a["reason"].to_list())==book["reasons"].get(arm,{}),"reason count")
        require(a.select(((pl.col("reason")=="opened")==pl.col("arb_id").is_not_null()).all()).item(),
                "unopened ID")
        require(a.select(((pl.col("old_unpriced")>0)==pl.col("old_sub").is_null()).all()).item(),"old mark")
        if not x.height:
            require(not any(t["direction"]==name for t in account["opens"]),"hidden trigger")
            continue
        joined = x.hstack(a.select("reason","arb_id","power","old_sub","old_unpriced","effective_depth","threshold_bp"))
        sent = joined.filter(pl.col("arb_id").is_not_null())
        targets = [t for t in account["opens"] if t["direction"]==name]
        for r,t in zip(sent.iter_rows(named=True),targets,strict=True):
            for k in ("arb_id","seq","ts","episode","short_qty","sub_qty","depth","effective_depth","old_unpriced"):
                require(r[k]==t[k],k)
            for k in ("power","old_sub","edge","immediate","new_sub","deposit","basket","threshold_bp"):
                require(r[k]==(None if t[k] is None else float(t[k])),k)
        counts = joined.group_by("episode",maintain_order=True).agg(
            pl.col("seq").first().alias("first_seq"),pl.col("seq").last().alias("last_seq"),
            pl.col("ts").first().alias("first_ts"),pl.col("ts").last().alias("last_ts"),
            pl.len().alias("updates"),pl.col("reason").first().alias("first_reason"),
            pl.col("reason").last().alias("last_reason"),(pl.col("reason")!="cutoff").sum().alias("before_cutoff"),
            (pl.col("short_qty")>0).sum().alias("short_updates"),
            (pl.col("short_qty")==0).any().alias("ever_full_exit"),
            pl.col("short_qty").first().alias("first_short_qty"),
            pl.col("edge").first().alias("first_edge"),pl.col("immediate").first().alias("first_immediate"),
            pl.col("basket").first().alias("first_basket"),
            pl.col("etf_age").first().alias("first_etf_age_ns"),
            pl.col("basket_age").first().alias("first_basket_age_ns"),
            pl.col("depth").first().alias("first_depth"),pl.col("effective_depth").first().alias("first_effective"),
            pl.col("old_sub").first().alias("first_old_sub"),pl.col("new_sub").first().alias("first_new_sub"),
            pl.col("deposit").first().alias("first_deposit"),pl.col("power").first().alias("first_power"),
            pl.col("threshold_bp").first().alias("first_threshold_bp"),
            pl.col("arb_id").count().alias("opens"),
            pl.col("ts").filter(pl.col("arb_id").is_not_null()).first().alias("opened_at"))
        require(Counter(counts["first_reason"].to_list())==book["first"][arm],"first decision")
        require(counts.filter(pl.col("opens")>0).height==book["taken"].get(arm,0),"taken")
        result.extend(dict(direction=name,arm=arm,**r) for r in counts.iter_rows(named=True))
    return result


def read_day(folder,day,row):
    guard("panel",[day])
    def read(label,cols=None):
        path = folder/(day+"_"+label+".parquet")
        require(sha(path)==row["files"][label]["sha"],"receipt hash")
        return pl.read_parquet(path,columns=cols,parallel="none",low_memory=True)
    market = read("market")
    actions = read("decisions")
    require(market.height==row["callbacks"] and actions.height==row["decisions"],"rows")
    require(market["seq"][0]==1 and market["seq"][-1]==market.height
            and market.select((pl.col("seq").diff().drop_nulls()==1).all()).item()
            and market["ts"].is_sorted(),"clock or sequence")
    require(market.select((pl.from_epoch("ts",time_unit="ns").dt.strftime("%Y%m%d")==day).all()).item(),"day")
    out = []
    for p,name in (("p","PREMIUM"),("d","DISCOUNT")):
        out.extend(verify_side(market,actions,p,name,row["sides"][name],row["arms"]))
    require(sum(x["updates"] for x in out)==actions.height,"extra decision")
    return out


def remote(tag,workspace):
    base,dest = train_gate.start(tag,"oppcheck",workspace)
    ref = json.loads((ROOT/"opps_ref.json").read_text())
    require(re.fullmatch("opps_[0-9a-f]{12}",ref["source"]),"source")
    folder = dest.parent/ref["source"]
    path = folder/"summary.json"
    require(sha(path)==ref["digest"],"summary")
    data = json.loads(path.read_text())
    days = sum(replay.BLOCKS,())
    require(set(days)==set(data["days"]) and data["ref"]==replay.REF_SHA,"training partition")
    record("opportunity_check","panel",days,run_id=tag,receipt=ref)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    gate = replay.ph.verify_gate(workspace/"outputs"/replay.ph.SOURCE/"summary.json")
    require(gate["metadata"]==train_gate.metadata(base),"metadata")
    cli_day = "20260717"
    cli = train_gate.check_day(base,cli_day,train_gate.recovery()[0][cli_day])["replay"]
    for k in ("bbo_checked","bbo_matched","trades","engine_trades","source_volume","engine_volume"):
        require(cli[k]==gate["days"][cli_day]["replay"][k],k)
    result = {}
    for d in sorted(days):
        result[d] = read_day(folder,d,data["days"][d])
        print(d,len(result[d]),flush=True)
    replay.ph.save(dest,"summary",dict(run_id=tag,ref=ref,days=result,cli={cli_day:cli},code=sha(Path(__file__))))
    (dest/"report.md").write_text("# Opportunity archive audit\n\nAll files and decisions verified.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    parser.add_argument("--source",default="opps_dee32a0b7a67")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        require(re.fullmatch("opps_[0-9a-f]{12}",args.source),"source")
        print(nas_check.dispatch_job("etf-srv",None,"oppcheck","opportunity_check",lambda p:pack(p,args.source)))
