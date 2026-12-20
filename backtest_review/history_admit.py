"""Read-only input QA for 159915. Does not grant training or benchmark access."""
import argparse
from bisect import bisect_left
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from datetime import date
from decimal import Decimal as D
import gc
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from arbbench.protocol import ROOT,BT,sha
from backtest_review import nas_inventory as inv
from hft_platform.arb.pcf import load_pcf,SubstituteFlag,PCFSnapshot
from hft_platform.data import ORDER,TRADE,DEPTH

ETF="159915.SZ"
CODES="159915.XSHE"
DAYS={"2026":116,"2025":242,"2024":242}
INDEX=ROOT/"research-plan/nas_days.csv"
INPUT={"order":ORDER,"trade":TRADE,"quote":(*DEPTH,"pre_close","price","acc_volume","trade_count")}
END="20260630"


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def pack(path,year):
    inv.pack(path)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__,"backtest_review/history_admit.py")
        z.write(INDEX,"research-plan/nas_days.csv")
        z.writestr("histyear",year)


def calendar(year):
    with (inv.RICE/"trading_calendar"/(year+".csv")).open(encoding="utf-8-sig") as f:
        return [r["trade_date"].replace("-","") for r in csv.DictReader(f)
                if r["trade_date"].replace("-","")<=END]


def selected(year,blocked):
    with INDEX.open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["day"].startswith(year) and r["day"]<=END]
    seq=calendar(year)
    require(seq==[r["day"] for r in rows] and len(seq)==len(set(seq)),"calendar")
    prior=dict(zip(seq,[calendar(str(int(year)-1))[-1]]+seq[:-1]))
    todo={}
    for r in rows:
        d=r["day"]
        if d=="20250930":
            require(r["v2"]=="absent" and r["v1"]=="absent","archive status")
            continue
        require(inv.allowed(d,blocked) and r["v2"]=="footers" and r["pcf_159915"]=="1","date or source "+d)
        use="v1" if year<"2026" and r["v1"]=="files" else "v2"
        rel=r[use+"_path"]
        require(re.fullmatch(r"tickparquet2?/\d{4}/(?:\d{6}/)?"+d,rel),"partition")
        todo[d]=(rel,prior[d])
    require(len(todo)==DAYS[year],"inventory drift")
    return todo


def metadata(year,todo):
    """Read date ordered streams through the QA cutoff, no later PCF observations."""
    print("reading PCF",year,flush=True)
    paths=[]
    for name in ("etf_cash_components","etf_components"):
        src=inv.RICE/name/(year+".csv")
        rows=[]
        with src.open("rb",buffering=2**20) as f:
            header=next(csv.reader([f.readline().decode("utf-8-sig")]))
            for raw in f:
                if year=="2026" and raw[:10]>b"2026-06-30":
                    break
                if raw[11:22]!=b"159915.XSHE":continue
                if raw[:10].decode().replace("-","") not in todo:continue
                row=dict(zip(header,next(csv.reader([raw.decode()])),strict=True))
                if "trading_date" in row:
                    require(row["trading_date"]==row["trade_date"],"component date")
                rows.append({k:v or None for k,v in row.items()})
        path=ROOT/(name+".parquet")
        pq.write_table(pa.Table.from_pylist(rows),path)
        paths.append(path)
    items={}
    for d,(_,previous) in todo.items():
        try:
            p=load_pcf(ETF,d,*paths)
            require(p.unit_shares==1_000_000 and len(p.components)==100,"basket count")
            require(p.pre_date==date.fromisoformat(previous).isoformat() and p.actual_cash_component is not None,
                    "PCF previous date or publication")
            require(p.nav_per_basket>0 and 0<=p.max_cash_ratio<=1,"NAV or cash ratio")
            require(all(c.exchange=="SZSE" and not c.is_cross_market and c.premium_ratio>=0 and
                        (c.shares>0 or c.substitute_flag==SubstituteFlag.MUST) and
                        (c.substitute_flag!=SubstituteFlag.MUST or
                         min(c.fixed_create_cash,c.fixed_redeem_cash)>0 or
                         (not c.shares and c.fixed_create_cash==c.fixed_redeem_cash==0))
                        for c in p.components),"substitution terms")
            items[d]=dict(pcf=p.to_dict(),stocks={c.symbol[:6] for c in p.components})
        except (ValueError,TypeError,ArithmeticError) as e:
            items[d]=dict(error=str(e),stocks=set())
    for name in ("trading_status","st_status"):
        records=defaultdict(dict)
        with (inv.RICE/name/(year+".csv")).open("rb") as f:
            next(f)
            for raw in f:
                market,code,day,status=raw.rstrip().split(b",")
                if year=="2026" and day>b"2026-06-30":break
                if market!=b"XSHE":continue
                d=day.decode().replace("-","")
                if d not in items or code.decode() not in items[d]["stocks"]:continue
                key=code.decode()
                require(status in (b"0",b"1") and key not in records[d],"status data "+name)
                records[d][key]=int(status)
        for d,item in items.items():
            item[name]=records[d]
    for d,item in items.items():
        item.pop("stocks")
    print("PCF ready",len(items),Counter(x.get("error","ok") for x in items.values()),flush=True)
    return items


def read(folder,kind,symbols):
    path=folder/(kind+".parquet")
    require(path.resolve(strict=True)==path,"path")
    before=path.stat()
    codes=sorted(symbols)
    values=pa.array(codes)
    cols=["wind_code","ts",*INPUT[kind]]
    with pq.ParquetFile(path) as reader:
        require(reader.schema_arrow.field("ts").type.tz=="Asia/Shanghai","timezone")
        index=reader.schema.names.index("wind_code")
        groups=[]
        for j in range(reader.num_row_groups):
            stat=reader.metadata.row_group(j).column(index).statistics
            if stat and stat.has_min_max:
                i=bisect_left(codes,stat.min)
                if i==len(codes) or codes[i]>stat.max:continue
            groups.append(j)
        parts=[]
        for b in reader.iter_batches(32768,row_groups=groups,columns=cols,use_threads=False):
            x=b.filter(pc.is_in(b.column("wind_code"),value_set=values))
            if x.num_rows:parts.append(x)
        require(parts,"empty "+kind)
        table=pa.Table.from_batches(parts)
    require(path.stat().st_mtime_ns==before.st_mtime_ns,"source changed")
    h=hashlib.sha256()
    h.update(str(table.schema.remove_metadata()).encode())
    for col in table.columns:
        a=col.combine_chunks()
        if pa.types.is_dictionary(a.type):a=pc.dictionary_decode(a)
        for buf in a.buffers():
            if buf is not None:h.update(buf)
    return pl.from_arrow(table),h.hexdigest()


def seconds(frame):
    return (frame["ts"].dt.epoch("ns").to_numpy()//10**9+28800)%86400


def issues_clock(frame,d):
    ts=frame["ts"]
    return ts.null_count()>0 or ts.min().strftime("%Y%m%d")!=d or ts.max().strftime("%Y%m%d")!=d


def l3(order,trade,r,errors):
    for kind,f in (("order",order),("trade",trade)):
        sec=seconds(f)
        n=len(sec)
        r[kind+"_rows"]=n
        r[kind+"_first"]=int(min(sec))
        r[kind+"_last"]=int(max(sec))
        if (min(sec)>34260 or max(sec)<53760 or not np.any((sec>=34200)&(sec<41400))
                or not np.any((sec>=46800)&(sec<53820))):
            errors.add(kind+"_session")
        if (f["ts"].dt.epoch("ns")%10000000!=0).any():errors.add(kind+"_clock")
        if (f["volume"]<=0).any():errors.add(kind+"_quantity")
    oid=order["exchange_order_id"]
    if oid.n_unique()!=order.height or (oid<=0).any():errors.add("order_ids")
    if trade["trade_id"].n_unique()!=trade.height:errors.add("trade_ids")
    if not set(trade["trade_code"].unique())<={"C","0"}:errors.add("trade_code")
    fills=trade.filter(pl.col("trade_code")=="0")
    if (fills["price"]<=0).any() or (fills["bid_order_id"]<=0).any() or (fills["ask_order_id"]<=0).any():
        errors.add("fill_fields")
    r.update(prints=fills.height,volume=int(fills["volume"].sum()))
    # Both sides of every execution and the one cancelled side debit their original order.
    refs=pl.concat([trade.select(pl.col(k).alias("id"),"ts","volume")
                    for k in ("bid_order_id","ask_order_id")]).filter(pl.col("id")!=0)
    if refs.height!=trade.height+fills.height:errors.add("reference_count")
    used=refs.group_by("id").agg(pl.col("ts").min(),pl.col("volume").cast(pl.Int64).sum())
    audit=used.join(order.select(pl.col("exchange_order_id").alias("id"),
        pl.col("volume").alias("posted"),pl.col("ts").alias("placed")),on="id",how="left")
    missing=audit.filter(pl.col("posted").is_null())
    r["missing"]=missing.height
    if missing.height:
        errors.add("missing_order")
        r["missing_example"]=sorted(missing["id"].to_list())[:3]
    for key,bad in (("overdraw",pl.col("volume")>pl.col("posted")),("backward",pl.col("ts")<pl.col("placed"))):
        rows=audit.filter(bad)
        r[key]=rows.height
        if rows.height:
            errors.add(key)
            r[key+"_example"]=sorted(rows["id"].to_list())[:3]


def book_check(q,symbols,r,errors):
    sec=(pl.col("ts").dt.epoch("ns")//10**9+28800)%86400
    per=q.group_by("wind_code").agg(
        (sec.is_between(34200,34260)).any().alias("am_start"),
        (sec.is_between(41340,41400)).any().alias("am_end"),
        (sec.is_between(46800,46860)).any().alias("pm_start"),
        (sec.is_between(53760,53819)).any().alias("pm_end"),
        pl.col("acc_volume").max().alias("volume"),
        pl.col("pre_close").max().alias("preclose"))
    r["missing_quotes"]=sorted(symbols-set(per["wind_code"]))
    r["covered"]=per.height-int(ETF in per["wind_code"])
    if r["missing_quotes"]:errors.add("missing_quotes")
    bad=per.filter(~pl.all_horizontal("am_start","am_end","pm_start","pm_end"))
    if bad.height:
        errors.add("quote_session")
        r["short_session"]=sorted(bad["wind_code"].to_list())
    dormant=per.filter((pl.col("volume")<=0)|(pl.col("preclose")<=0))
    if dormant.height:
        errors.add("zero_volume_or_reference")
        r["inactive"]=sorted(dormant["wind_code"].to_list())
    r["quote_rows"]=q.height
    etf=q.filter(pl.col("wind_code")==ETF).sort("ts",maintain_order=True)
    require(etf.height>0,"no ETF quote")
    r.update(etf_quotes=etf.height,last_volume=int(etf["acc_volume"][-1]),last_count=int(etf["trade_count"][-1]))
    if int(seconds(etf)[-1])<54000:errors.add("close_missing")
    if r.get("volume")!=r["last_volume"] or r.get("prints")!=r["last_count"]:errors.add("close_totals")
    return etf

def replay(day,quotes,trade,cli):
    with TemporaryDirectory(dir=BT/".tmp_disk") as tmp:
        path=Path(tmp)
        for frame,name in [(quotes,"quote"),(trade,"trade")]:
            frame.write_parquet(path/(name+".parquet"))
        if cli:
            cmd=[sys.executable,"-B",str(BT/"replay_etf.py"),tmp,"--date",day,"--symbol",ETF]
            proc=subprocess.run(cmd,text=True,capture_output=True)
            require(proc.returncode==0,proc.stderr[-240:] or "CLI mismatch")
            row=json.loads(proc.stdout)
        else:
            if str(BT) not in sys.path:sys.path.insert(0,str(BT))
            from replay_etf import replay as morning
            row=morning(path,day,ETF,0.001)
        require(row["bbo_checked"]==row["bbo_matched"]>0 and
                row["trades"]==row["engine_trades"]>0 and row["source_volume"]==row["engine_volume"]>0,
                "morning mismatch")
        return dict(cli=cli,**row)


def check_day(day,rel,item,cli=False):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    r=dict(day=day,partition=rel,hashes={})
    errors=set()
    try:
        require(day<=END and day[:4] in DAYS and rel.endswith("/"+day),"scope")
        folder=inv.NAS/rel
        require(inv.inspect(folder,rel.startswith("tickparquet2/")) in ("footers","files"),"partition")
        require("pcf" in item,item.get("error","missing PCF"))
        p=PCFSnapshot.from_dict(item["pcf"])
        r["hashes"]["pcf_status"]=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()
        symbols={ETF}|{c.symbol for c in p.components if c.shares}
        r["zero_shares"]=sorted(c.symbol for c in p.components if not c.shares)
        r["required"]=len(symbols)-1
        required={s[:6] for s in symbols if s!=ETF}
        for name in ("trading_status","st_status"):
            if not required.issubset(item[name]):errors.add("missing_"+name)
        r.update(unit=p.unit_shares,stocks=len(p.components),estimate=str(p.est_cash_component),
                 pre_date=p.pre_date,terms=Counter(c.substitute_flag.value for c in p.components),
                 suspended=sorted(k for k,v in item["trading_status"].items() if v),
                 st=sorted(k for k,v in item["st_status"].items() if v))
        if required.intersection(r["suspended"]):errors.add("suspension")
        if required.intersection(r["st"]):errors.add("st_review")
        frames={}
        for kind in ("order","trade","quote"):
            f,h=read(folder,kind,symbols if kind=="quote" else {ETF})
            r["hashes"][kind]=h
            if issues_clock(f,day):errors.add(kind+"_date")
            if any(f.null_count().row(0)):
                errors.add(kind+"_null")
                r[kind+"_nulls"]={k:v for k,v in f.null_count().to_dicts()[0].items() if v}
            if kind!="quote":
                frames[kind]=f
                if kind=="trade" and not any(k.endswith(("_null","_date")) for k in errors):
                    l3(frames.pop("order"),frames["trade"],r,errors)
            elif "quote_date" not in errors:
                q=book_check(f,symbols,r,errors)
        del f
        if not errors:
            r["morning"]=replay(day,q,frames["trade"],cli)
    except Exception as exc:
        errors.add("failed_check")
        r["exception"]=type(exc).__name__+": "+str(exc)[:240]
    r["issues"]=sorted(errors)
    r["pass"]=not errors
    gc.collect()
    pa.default_memory_pool().release_unused()
    return r


def put(dest,name,data):
    tmp=dest/(name+".part")
    tmp.write_text(json.dumps(data,sort_keys=True,ensure_ascii=True))
    tmp.replace(dest/(name+".json"))


def remote(tag,workspace):
    year=(ROOT/"histyear").read_text()
    require(year in DAYS and re.fullmatch("hist"+year+"_[0-9a-f]{12}",tag)
            and ROOT==Path.home()/"projects/ETFbacktest/.tmp_disk"/tag
            and os.path.ismount(inv.NAS) and workspace==inv.NAS/Path.home().name/"etf_workspace","isolation")
    dest=workspace/"outputs"/tag
    dest.mkdir()
    exclude=inv.blocked()
    todo=selected(year,exclude)
    plan=dict(run_id=tag,role="historical_input_qa_only",index=sha(INDEX),year=year,days=list(todo),
              code=sha(Path(__file__)),bundle=sha(BT/".tmp_disk/probe.zip"))
    put(dest,"plan",plan)
    meta=metadata(year,todo)
    require(any("pcf" in m for m in meta.values()),"no PCF loaded")
    results={}
    def batch(ds):
        with ProcessPoolExecutor(2,mp_context=get_context("spawn")) as pool:
            jobs={pool.submit(check_day,d,todo[d][0],meta[d],n==0 and not results):d for n,d in enumerate(ds)}
            for job in as_completed(jobs):
                d=jobs[job]
                row=job.result()
                results[d]=row
                put(dest,d,row)
                print(len(results),d,row["issues"],row.get("exception",""),flush=True)
    days=list(todo)
    batch(days[:4])
    require(not all("failed_check" in r["issues"] for r in results.values()),"systematic errors")
    for start in range(4,len(days),28):
        batch(days[start:start+28])
    require(set(results)==set(todo) and inv.blocked()==exclude,"coverage or locks")
    if not any(r.get("morning",{}).get("cli") for r in results.values()):
        sample=next((d for d in todo if results[d]["pass"]),None)
        if sample:
            checked=check_day(sample,todo[sample][0],meta[sample],True)
            require(checked["pass"] and checked["hashes"]==results[sample]["hashes"],"CLI repeat")
            results[sample]=checked
            put(dest,sample,checked)
    counts=Counter(k for r in results.values() for k in r["issues"])
    ok=sum(r["pass"] for r in results.values())
    put(dest,"summary",dict(plan=plan,accepted=ok,counts=counts,days=results))
    (dest/"report.md").write_text(f"# Input QA {year}\n\n{ok}/{len(todo)} days passed. No training.\n")
    print(year,ok,counts,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year",choices=DAYS,default="2026")
    parser.add_argument("--remote")
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    else:
        print(inv.dispatch_job("etf-srv",None,"hist"+args.year,"history_admit",lambda p:pack(p,args.year)))
