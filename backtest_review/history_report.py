"""Build a portable historical input QA registry. Never modifies training partitions."""
import argparse
from collections import Counter
from datetime import date
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
INDEX=ROOT/"research-plan/nas_days.csv"
OUT=ROOT/"backtest_review/history_1218"
YEARS={"2026":116,"2025":242,"2024":242}
MISSING="20250930"
END="20260630"


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def validate(row,idx,alternate=False):
    day=row["day"]
    require(day==idx["day"] and day<=END and day[:4] in YEARS and day!=MISSING,day)
    version="v1" if day<"20260101" and idx["v1"]=="files" else "v2"
    if alternate:version="v2" if version=="v1" else "v1"
    require(idx[version+"_path"]==row["partition"],day+" partition")
    errors=row["issues"]
    require(row["pass"]==(not errors) and len(errors)==len(set(errors)),day+" status")
    if not errors:
        require(set(row["hashes"])=={"order","trade","quote","pcf_status"} and
                all(len(h)==64 for h in row["hashes"].values()),day+" hashes")
        require(row["unit"]==1000000 and row["stocks"]==sum(row["terms"].values())==100 and
                row["covered"]==row["required"]==100-len(row["zero_shares"]) and not row["missing_quotes"]
                and date.fromisoformat(row["pre_date"])<date.fromisoformat(day),day+" PCF")
        zero={s[:6] for s in row["zero_shares"]}
        require(not (set(row["suspended"])-zero) and
                (not (set(row["st"])-zero) or row.get("st_verified")),day+" status")
        require(row["missing"]==row["overdraw"]==row["backward"]==0 and
                row["last_count"]==row["prints"]>0 and row["last_volume"]==row["volume"]>0,day+" totals")
        m=row["morning"]
        require(m["symbol"]=="159915.SZ" and m["bbo_matched"]==m["bbo_checked"]>0 and
                m["trades"]==m["engine_trades"]>0 and m["engine_volume"]==m["source_volume"]>0,day+" morning")
    return version


def flags(row):
    reason=row.get("exception","")
    if row["issues"]==["failed_check"]:
        if reason=="ValueError: empty order":return ["no_orders"]
        if reason=="ValueError: empty trade":return ["no_trades"]
        if "NaN to integer" in reason and "last_volume" in row:return ["morning_nan"]
    # The first receipt also flagged a missing comparison as unequal. When
    # null timestamps prevented the L3 checks, no mismatch was established.
    return sorted("totals_unchecked" if f=="close_totals" and "prints" not in row else f
                  for f in row["issues"])


def day_row(idx,source,row,alternate=False):
    day=idx["day"]
    version=validate(row,idx,alternate)
    m=row.get("morning",{})
    result=dict(day=day,year=day[:4],status="qa_pass" if row["pass"] else "quarantine",block="",
                source=source,version=version,partition=row["partition"],issues="|".join(flags(row)))
    for k in ("pre_date","unit","stocks","estimate","required","covered","order_rows","trade_rows","quote_rows",
              "etf_quotes","order_first","order_last","trade_first","trade_last","missing","overdraw","backward",
              "prints","last_count","volume","last_volume"):
        result[k]=row.get(k)
    for k in ("order","trade","quote"):
        result[k+"_null_fields"]="|".join(name+"="+str(n) for name,n in sorted(row.get(k+"_nulls",{}).items()))
    result["order_null_ts"]=row.get("order_nulls",{}).get("ts",0)
    result["trade_null_ts"]=row.get("trade_nulls",{}).get("ts",0)
    result["quote_null_ts"]=row.get("quote_nulls",{}).get("ts",0)
    for k in ("zero_shares","suspended","st","missing_quotes","inactive","short_session","missing_example",
              "overdraw_example","backward_example"):
        result[k]="|".join(map(str,row.get(k,[])))
    for k in ("cli","bbo_checked","bbo_matched","trades","engine_trades","source_volume","engine_volume"):
        result["morning_"+k]=m.get(k)
    for k in ("pcf_status","order","trade","quote"):
        result[k+"_sha"]=row["hashes"].get(k)
    result["st_verified"]=row.get("st_verified",False)
    result["terms"]="|".join(k+"="+str(n) for k,n in sorted(row.get("terms",{}).items()))
    return result


def intervals(rows):
    """Never bridge a quarantined or archive-only trading day, year or data version."""
    current=None
    groups=[]
    for r in rows:
        r["block"]=""
        if r["status"]!="qa_pass":
            current=None
            continue
        if current is None or (r["year"],r["version"])!=(current["year"],current["version"]):
            current=dict(year=r["year"],version=r["version"],start=r["day"],end=r["day"],days=0)
            groups.append(current)
        current["days"]+=1
        current["end"]=r["day"]
        r["block"]=current["start"]
    return groups


def render(files,alternate=None):
    index=read(INDEX)
    rows=[]
    info=dict(index_sha=sha(INDEX),role="historical_input_qa_only",reports={},years={})
    for path in files:
        x=json.loads(path.read_text(encoding="utf8"))
        p=x["plan"]
        year=p["year"]
        require(year in YEARS and year not in info["years"] and p["index"]==info["index_sha"] and
                p["role"]==info["role"],"unregistered or duplicate batch")
        expected=[r for r in index if r["day"].startswith(year) and r["day"]<=END]
        dates=[r["day"] for r in expected if r["day"]!=MISSING]
        days=x["days"]
        require(dates==p["days"]==sorted(days) and len(days)==YEARS[year],"historical coverage")
        require(sum(v["pass"] for v in days.values())==x["accepted"] and
                Counter(i for v in days.values() for i in v["issues"])==x["counts"],"totals")
        require(not x["accepted"] or any(r.get("morning",{}).get("cli") for r in days.values()),"CLI missing")
        info["reports"][p["run_id"]]=dict(sha=sha(path),code=p["code"],bundle=p["bundle"])
        info["years"][year]=dict(candidates=len(days),passed=x["accepted"],quarantined=len(days)-x["accepted"],
                                 issues=dict(Counter(f for r in days.values() for f in flags(r))))
        for idx in expected:
            d=idx["day"]
            if d==MISSING:
                rows.append(dict(day=d,year=year,status="archive_only",issues="no_partition"))
            else:
                rows.append(day_row(idx,p["run_id"],days[d]))
    rows.sort(key=lambda r:r["day"])
    extra={}
    if alternate:
        alt=json.loads(alternate.read_text(encoding="utf8"))
        require(alt["refs"]=={k:r["sha"] for k,r in info["reports"].items()},"alternate sources")
        choices={r["day"]:r for r in index}
        wanted=set()
        for r in rows:
            if r["status"]!="quarantine" or set(r["issues"].split("|")) & {"suspension","st_review"}:continue
            d=r["day"]
            if choices[d]["v1"]=="files" and choices[d]["v2"]=="footers":wanted.add(d)
        require(wanted==set(alt["days"]),"missing alternate")
        retries=[]
        for d,x in sorted(alt["days"].items()):
            retries.append(day_row(choices[d],alt["run_id"],x,True))
        extra["alternates"]=retries
        info["alternate"]=dict(run=alt["run_id"],sha=sha(alternate),code=alt["code"],checker=alt["checker"],
                               tested=len(retries),passed=sum(r["status"]=="qa_pass" for r in retries))
        diag=alt["diagnostic"]
        if diag:
            extra["diagnostics"]=[dict(day=k,stage=r["stage"],line=r.get("line"),ts=r.get("ts"),
                                     error=r.get("error")) for k,r in sorted(diag.items())]
        lookup={r["day"]:r for r in retries}
        old={r["day"]:r for r in rows}
        require(set(alt["rechecked"])=={d for d,r in old.items() if r["issues"]=="st_review"},"ST coverage")
        checks=[]
        for d,x in sorted(alt["rechecked"].items()):
            check=day_row(choices[d],alt["run_id"],x)
            require(all(old[d][key+"_sha"]==check[key+"_sha"] for key in ("order","trade","quote","pcf_status")),
                    "different ST inputs")
            lookup[d]=check
            checks.append(check)
        if checks:extra["st_checks"]=checks
        info["alternate"]["st_verified"]=sum(r["status"]=="qa_pass" for r in checks)
        extra["primary"]= [r.copy() for r in rows if r["status"]=="quarantine"]
        for i,r in enumerate(rows):
            d=r["day"]
            if d in lookup and lookup[d]["status"]=="qa_pass":
                require(r["pcf_status_sha"]==lookup[d]["pcf_status_sha"],"PCF differs")
                rows[i]=lookup[d].copy()
                rows[i]["primary_issues"]=r["issues"]
                rows[i]["primary_version"]=r["version"]
            else:
                r["primary_issues"]=r["issues"]
                r["primary_version"]=r.get("version")
        for year,item in info["years"].items():
            selected=[r for r in rows if r["year"]==year and r["status"]!="archive_only"]
            item["primary_passed"]=item["passed"]
            item["passed"]=sum(r["status"]=="qa_pass" for r in selected)
            item["quarantined"]=len(selected)-item["passed"]
            item["issues"]=dict(Counter(f for r in selected for f in r["issues"].split("|") if f))
    groups=intervals(rows)
    return {"days":rows,"blocks":groups,**extra},info


def save(files,out,alternate=None):
    tables,info=render(files,alternate)
    out.mkdir(parents=True,exist_ok=True)
    info["tables"]={}
    for name,rows in tables.items():
        p=out/(name+".csv")
        with p.open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        info["tables"][p.name]=sha(p)
    (out/"manifest.json").write_text(json.dumps(info,sort_keys=True,indent=2)+"\n",encoding="utf8",newline="\n")


def verify(root):
    meta=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    require(sha(INDEX)==meta["index_sha"],"source index")
    for name,h in meta["tables"].items():
        require(sha(root/name)==h,name)
    rows=read(root/"days.csv")
    require([r["day"] for r in rows]==[i["day"] for i in read(INDEX) if i["day"][:4] in meta["years"]
            and i["day"]<=END],"calendar")
    starts=[r["block"] for r in rows]
    groups=intervals(rows)
    require([r["block"] for r in rows]==starts and read(root/"blocks.csv")==
            [{k:str(v) for k,v in r.items()} for r in groups],"blocks")
    for r in rows:
        if r["status"]=="archive_only":
            require(r["day"]==MISSING,"unexpected gap")
            continue
        require((r["source"] in meta["reports"] or r["source"]==meta.get("alternate",{}).get("run")) and (r["status"]=="qa_pass")==bool(not r["issues"]),"status")
        if r["status"]=="qa_pass":
            for a,b in (("prints","last_count"),("volume","last_volume"),("required","covered"),
                        ("morning_bbo_matched","morning_bbo_checked"),("morning_trades","morning_engine_trades"),
                        ("morning_source_volume","morning_engine_volume")):
                require(int(r[a])==int(r[b])>0,r["day"]+a)
            require(r["missing"]==r["overdraw"]==r["backward"]=="0","references")
    for year,v in meta["years"].items():
        cnt=Counter(r["status"] for r in rows if r["year"]==year)
        require(cnt["qa_pass"]==v["passed"] and cnt["quarantine"]==v["quarantined"] and
                v["passed"]+v["quarantined"]==YEARS[year],"year count")
    return meta["years"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",nargs="+",type=Path)
    parser.add_argument("--out",default=OUT,type=Path)
    parser.add_argument("--alternate",type=Path)
    args=parser.parse_args()
    if args.inputs:
        save(args.inputs,args.out,args.alternate)
    print(verify(args.out))
