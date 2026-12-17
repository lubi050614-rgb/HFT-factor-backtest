"""Read-only NAS inventory and symbol-level samples via the capped project dispatcher."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import ROOT, AF, BT, locks, sha, dump
from backtest_review.nas_check import dispatch_job

NAS = Path("/mnt/nas")
RICE = NAS/"data/riceQuant/whole_history"
TICK = ("tickparquet2","tickparquet")
TABLES = ("order","trade","quote")
CODES = ("159915","159919")
SAMPLES = ("20240102","20250102","20260702")
MORE = ("20220104","20230103","20240102","20240401","20240701","20241008",
        "20250102","20250401","20250701","20251009","20260105","20260401","20260702")
END = "20260831"


def pack(path):
    with ZipFile(path,"x",compression=ZIP_DEFLATED) as z:
        for f in ("arbbench/__init__.py","arbbench/protocol.py","microbench/__init__.py",
                  "microbench/protocol.py","backtest_review/nas_check.py","backtest_review/nas_inventory.py"):
            z.write(ROOT/f,f)
        for src in sorted((AF/"python/hft_autofactor").rglob("*.py")):
            z.write(src,src.relative_to(AF/"python").as_posix())
        z.writestr("hft-autofactor/.local_out/explore/holdout_locks.jsonl",
                   json.dumps(dict(holdout_dates=sorted(locks())))+"\n")


def blocked():
    days=locks()
    base=Path.home()/"projects/ETFbacktest/.tmp_disk"
    files=list(base.glob("*/hft-autofactor/.local_out/explore/holdout_locks.jsonl"))
    for root in (Path.home()/"projects/hft-autofactor",Path.home()/"projects/ETF/hft-autofactor"):
        files.extend(root.glob(".local_out*/explore/holdout_locks.jsonl"))
    for path in files:
        if "daily" in path.parent.parent.name:
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                days.update(str(d).replace("-","") for d in json.loads(line)["holdout_dates"])
    return days


def allowed(day,exclude):
    return bool(re.fullmatch("[0-9]{8}",day) and day<=END and day not in exclude
                and date.fromisoformat(day))


def partitions(root):
    # V2 has some 2023 dates inside 2024. Legacy mixes YYYYMM and YYYYMMDD.
    for year in sorted(root.iterdir()):
        if not re.fullmatch("20[0-9]{2}",year.name) or year.is_symlink():
            continue
        for p in sorted(year.iterdir()):
            if re.fullmatch("[0-9]{8}",p.name):
                yield p
            elif re.fullmatch("[0-9]{6}",p.name) and not p.is_symlink():
                for d in sorted(p.iterdir()):
                    if re.fullmatch("[0-9]{8}",d.name):
                        yield d


def inspect(folder,modern):
    import pyarrow.parquet as pq
    if folder.is_symlink() or not folder.is_dir():
        return "unexpected_path"
    try:
        files=[folder/(k+".parquet") for k in TABLES]
        if not all(p.is_file() and not p.is_symlink() and p.stat().st_size>8 and os.access(p,os.R_OK)
                   for p in files):
            return "missing_or_unreadable"
        if not modern:
            return "files"
        info=json.loads((folder/"_complete.json").read_text())
        if info["trade_date"]!=folder.name or info["partial"] is not False:
            return "partial_or_misdated"
        for k,p in zip(TABLES,files,strict=True):
            m=info["datasets"][k]
            if p.stat().st_size!=m["bytes"] or m["rows"]<=0:
                return "size_mismatch"
            with pq.ParquetFile(p) as pf:
                if (pf.metadata.num_rows!=m["rows"] or
                        not {"wind_code","ts"}<=set(pf.schema_arrow.names)):
                    return "footer_mismatch"
        return "footers"
    except (KeyError,ValueError,OSError,TypeError) as e:
        return type(e).__name__


def catalog(exclude):
    records=defaultdict(dict)
    for kind in TICK:
        for i,p in enumerate(partitions(NAS/kind)):
            day=p.name
            if kind in records[day]:
                raise ValueError("duplicate date in "+kind+" "+day)
            status=inspect(p,kind==TICK[0]) if allowed(day,exclude) else "name_only"
            records[day][kind]=dict(path=str(p.relative_to(NAS)),status=status)
            if i%100==0:
                print(kind,i,day,status,flush=True)
    return records


def pcf(exclude):
    """Read only identifiers, dates, basket counts and creation units. CSV sorted by date."""
    rows=defaultdict(dict)
    for year in ("2024","2025","2026"):
        for table in ("etf_cash_components","etf_components"):
            path=RICE/table/(year+".csv")
            print("PCF",table,year,flush=True)
            last=""
            with path.open("rb",buffering=2**20) as f:
                header=next(csv.reader([f.readline().decode("utf-8-sig")]))
                if header[:2]!=["trade_date","order_book_id"]:
                    raise ValueError("unexpected header")
                # Never open a later daily price partition. Stop this sorted PCF stream at the cutoff.
                for raw in f:
                    if year=="2026" and raw[:10]>b"2026-08-31":
                        break
                    if raw[11:22] not in (b"159915.XSHE",b"159919.XSHE"):
                        continue
                    day=raw[:10].decode().replace("-","")
                    if day<last or day[:4]!=year:
                        raise ValueError("unsorted PCF dates")
                    last=day
                    if not allowed(day,exclude):
                        continue
                    r=dict(zip(header,next(csv.reader([raw.decode()])),strict=True))
                    code=r["order_book_id"].split(".")[0]
                    item=rows[day].setdefault(code,dict(cash=0,unit=0,stocks=set(),duplicates=0))
                    if table=="etf_cash_components":
                        item["cash"]+=1
                        item["unit"]=int(float(r["unit_subscribe_redeem"] or 0))
                    elif r["stock_code"]!="159900":
                        if r["stock_code"] in item["stocks"]:
                            item["duplicates"]+=1
                        item["stocks"].add(r["stock_code"])
    for day in rows:
        for item in rows[day].values():
            item["stocks"]=len(item["stocks"])
            item["present"]=item["cash"]==1 and item["unit"]>0 and item["stocks"]>0 and not item["duplicates"]
    return rows


def sample(folder,diagnose=False,compare=False):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import numpy as np
    symbols=("159915.SZ","159919.SZ","300750.SZ")
    data={s:{} for s in symbols}
    spans={s:{} for s in symbols}
    nulls={s:Counter() for s in symbols}
    for k in TABLES:
        fields={"order":["exchange_order_id"],"trade":["bid_order_id","ask_order_id","trade_code"],
                "quote":["bid_price_1","ask_price_1"]}[k]
        if compare:
            from hft_platform.data import ORDER, TRADE, DEPTH
            fields=list({"order":ORDER,"trade":TRADE,"quote":DEPTH}[k])
        with pq.ParquetFile(folder/(k+".parquet")) as pf:
            ix=pf.schema.names.index("wind_code")
            groups=[]
            for i in range(pf.num_row_groups):
                stats=pf.metadata.row_group(i).column(ix).statistics
                if not stats or not stats.has_min_max or any(stats.min<=s<=stats.max for s in symbols):
                    groups.append(i)
            codes=pa.array(symbols)
            if diagnose and len(groups)>max(50,pf.num_row_groups*.8):
                raise ValueError("no efficient symbol pruning")
            for batch in pf.iter_batches(32768,row_groups=groups,columns=["wind_code","ts",*fields],use_threads=False):
                subset=batch.filter(pc.is_in(batch.column("wind_code"),value_set=codes))
                if not subset.num_rows:
                    continue
                for s in symbols:
                    hit=subset.filter(pc.equal(subset.column("wind_code"),s))
                    if not hit.num_rows:
                        continue
                    ts=hit.column("ts")
                    nulls[s][k]+=ts.null_count
                    if not diagnose and ts.null_count:
                        raise ValueError("null timestamp")
                    data[s].setdefault(k,[]).append(hit)
                    if ts.null_count==len(ts):
                        continue
                    bounds=[t.isoformat() for t in pc.min_max(ts).as_py().values()]
                    if not diagnose and any(t[:10].replace("-","")!=folder.name for t in bounds):
                        raise ValueError("wrong date")
                    prior=spans[s].get(k,bounds)
                    spans[s][k]=[min(prior[0],bounds[0]),max(prior[1],bounds[1])]
        print(folder.name,k,{s:sum(b.num_rows for b in data[s].get(k,())) for s in symbols},flush=True)
    out={}
    for s,parts in data.items():
        frames={k:pa.Table.from_batches(v) for k,v in parts.items()}
        result={k:frames[k].num_rows if k in frames else 0 for k in TABLES}
        if diagnose:
            result["ranges"]=spans[s]
            result["null_ts"]=dict(nulls[s])
            result["day_ok"]=not any(nulls[s].values()) and len(spans[s])==3 and all(
                t[:10].replace("-","")==folder.name for pair in spans[s].values() for t in pair)
        if compare:
            result["fingerprints"]={}
            result["null_keys"]={}
            for k,frame in frames.items():
                bad=frame.filter(pc.is_null(frame["ts"]))
                if bad.num_rows:
                    result["null_keys"][k]={n:bad[n].null_count for n in bad.column_names}
                valid=frame.filter(pc.is_valid(frame["ts"]))
                # Compare all decision-relevant fields in the original order using canonical dtypes.
                import hashlib
                h=hashlib.sha256()
                for n in valid.column_names:
                    if n=="wind_code":
                        continue
                    a=valid[n].combine_chunks()
                    if n=="ts":
                        a=pc.cast(a,pa.timestamp("ns",tz="Asia/Shanghai"))
                    if pa.types.is_dictionary(a.type):
                        a=a.dictionary_decode()
                    if pa.types.is_integer(a.type) or pa.types.is_timestamp(a.type):
                        buf=pc.fill_null(pc.cast(a,pa.int64()),-9223372036854775808).to_numpy().tobytes()
                    else:
                        buf=json.dumps(a.to_pylist(),separators=(",",":")).encode()
                    h.update(n.encode()+b"="+hashlib.sha256(buf).digest())
                result["fingerprints"][k]=h.hexdigest()
        if result.get("day_ok",True) and all(result[k] for k in TABLES):
            ids=frames["order"]["exchange_order_id"].to_numpy()
            trades=frames["trade"]
            refs=np.unique(np.concatenate([trades[n].to_numpy() for n in ("bid_order_id","ask_order_id")]))
            refs=refs[refs!=0]
            result.update(missing_order_ids=int((~np.isin(refs,ids)).sum()),duplicate_order_ids=len(ids)-len(np.unique(ids)),
                          off_10ms=sum(int(np.count_nonzero(pc.cast(frames[k]["ts"].drop_null(),pa.int64()).to_numpy()
                            % {"ns":10000000,"us":10000,"ms":10}[frames[k]["ts"].type.unit])) for k in ("order","trade")))
        out[s]=result
    return out


def investigate(out,tag,exclude):
    details={}
    compare=tag.startswith("nascompare_")
    for d in MORE:
        if compare and not "20240401"<=d<="20250701":
            continue
        if not allowed(d,exclude):
            raise ValueError("locked sample")
        for kind in (TICK[1:] if d.startswith("2022") else TICK if d<"20251001" else TICK[:1]):
            path=NAS/kind/("2024" if kind==TICK[0] and d.startswith("2023") else d[:4])
            if kind==TICK[1]:
                path=path/d[:6]
            path=path/d
            key=kind+"/"+d
            try:
                status=inspect(path,kind==TICK[0])
                if status not in ("footers","files"):
                    raise ValueError(status)
                details[key]=sample(path,diagnose=True,compare=compare)
            except (KeyError,ValueError,OSError,TypeError) as e:
                details[key]=dict(error=str(e)[:250])
            print(key,details[key].get("error") or details[key]["159915.SZ"],flush=True)
            dump(out/"progress.json",details)
    if blocked()!=exclude:
        raise ValueError("lock drift")
    dump(out/"summary.json",dict(tag=tag,details=details,bundle=sha(BT/".tmp_disk/probe.zip")))
    (out/"report.md").write_text("# NAS date and order reference checks\n\n"+str(len(details))+" partitions\n")


def remote(tag,workspace):
    import pyarrow as pa
    if (not re.fullmatch("nas(index|sample|compare)_[a-f0-9]{12}",tag) or not os.path.ismount(NAS)
        or ROOT!=Path.home()/"projects/ETFbacktest/.tmp_disk"/tag
        or workspace!=NAS/Path.home().name/"etf_workspace"):
        raise ValueError("isolated NAS dispatch required")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    out=workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    exclude=blocked()
    if tag.startswith(("nassample_","nascompare_")):
        return investigate(out,tag,exclude)
    dump(out/"plan.json",dict(end=END,samples=SAMPLES,role="inventory_only",bundle=sha(BT/".tmp_disk/probe.zip")))
    samples={}
    for d in SAMPLES:
        if not allowed(d,exclude):
            raise ValueError("sample locked")
        path=NAS/TICK[0]/d[:4]/d
        status=inspect(path,True)
        print(d,status,flush=True)
        if status!="footers":
            samples[d]=dict(error=status)
        else:
            try:
                samples[d]=sample(path)
            except (OSError,ValueError,KeyError) as e:
                samples[d]=dict(error=str(e)[:250])
                print(d,samples[d],flush=True)
        dump(out/"samples.json",samples)
    records=catalog(exclude)
    dump(out/"catalog.json",records)
    pcfs=pcf(exclude)
    for d,items in pcfs.items():
        records[d]["pcf"]=items
    calendars={}
    for year in range(2022,2027):
        with (RICE/"trading_calendar"/f"{year}.csv").open(encoding="utf-8-sig") as stream:
            dates={r["trade_date"].replace("-","") for r in csv.DictReader(stream)}
        calendars[str(year)]=sorted(d for d in dates if allowed(d,exclude) and d.startswith(str(year)))
    if blocked()!=exclude:
        raise ValueError("lock drift")
    derived=workspace/"derived/arb_baskets/arb_recover_1215"
    archived={name:sorted(p.name for p in (derived/name/"159915.SZ").iterdir() if allowed(p.name,exclude))
              for name in (".","halted")}
    result=dict(tag=tag,end=END,days=records,calendar=calendars,archives=archived,samples=samples)
    dump(out/"summary.json",result)
    lines=["# NAS input inventory",""]
    for year,ds in calendars.items():
        lines.append(str(year)+" "+str(len(ds))+" calendar dates")
        for k in TICK:
            lines.append(k+" "+str(Counter(records.get(d,{}).get(k,{}).get("status","absent") for d in ds)))
    (out/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    parser.add_argument("--sample",action="store_true")
    parser.add_argument("--compare",action="store_true")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,Path(args.workspace))
    else:
        mode="nascompare" if args.compare else "nassample" if args.sample else "nasindex"
        print(dispatch_job("etf-srv",None,mode,"nas_inventory",pack))
