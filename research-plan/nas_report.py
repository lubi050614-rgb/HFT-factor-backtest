"""Render the three lightweight NAS receipts, without opening price files."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS={
    "nasindex_9fc699c5db1e": "e2d7decaf66c695d3f1a287ec39f970715ff0325f1541ddfc93c74edc27cbd7c",
    "nassample_91d0d2b5b17d": "b287846f4b302b29dd214baa3bd3cb79840425275396490790d8fb2d4857f148",
    "nascompare_8582bfaa3233": "aa6843cfb9ac7abf7a6fea6a81b684f7278b40d15f1056ae56a70728ae4bc7ca"
}


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def write(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render():
    receipts={}
    hashes={}
    for name in RUNS:
        path=HERE/"receipts"/(name+".json")
        data=path.read_bytes()
        receipt=json.loads(data)
        check(receipt["tag"]==name,"unexpected run")
        receipts[name]=receipt
        hashes[name]=hashlib.sha256(data).hexdigest()
    check(hashes==RUNS,
          "inventory receipt digest changed")
    inv,sample,compare=receipts.values()
    raw=inv["days"]
    check(inv["end"]=="20260831","date scope")
    for day,d in raw.items():
        if day>inv["end"]:
            check("pcf" not in d and all(v["status"]=="name_only" for v in d.values()),"late read")
    with (HERE/"coverage.csv").open(encoding="utf8") as file:
        old={r["day"]:r["status"] for r in csv.DictReader(file)}
    for name,status in ((".","verified"),("halted","halted")):
        check(set(inv["archives"][name])=={d for d,v in old.items() if v==status},"archive mismatch")
    summary={}
    rows=[]
    for year,ds in inv["calendar"].items():
        stats=Counter()
        check(len(ds)==len(set(ds)) and max(ds)<=inv["end"],"calendar")
        for d in ds:
            parts=raw.get(d,{})
            v2=parts.get("tickparquet2",{})
            v1=parts.get("tickparquet",{})
            ok=v2.get("status")=="footers"
            legacy=v1.get("status")=="files"
            row=dict(day=d,v2=v2.get("status","absent"),v1=v1.get("status","absent"),
                     v2_path=v2.get("path",""),v1_path=v1.get("path",""),baseline_159915=old.get(d,""))
            stats.update(dict(calendar=1,v2=int(ok),v1=int(legacy),union=int(ok or legacy)))
            for code in ("159915","159919"):
                p=parts.get("pcf",{}).get(code,{})
                present=bool(p.get("present"))
                row["pcf_"+code]=int(present)
                row["unit_"+code]=p.get("unit","")
                row["components_"+code]=p.get("stocks","")
                stats["pcf_"+code]+=int(present)
                stats["v2_pcf_"+code]+=int(present and ok)
                stats["either_pcf_"+code]+=int(present and (ok or legacy))
            rows.append(row)
        summary[year]=dict(stats)
    samples=[]
    matches=0
    for key,items in sample["details"].items():
        kind,d=key.split("/")
        check("error" not in items and d<=inv["end"],"bad sample "+key)
        for code,r in items.items():
            check(set(r["null_ts"])<=set(("order","trade","quote")),"schema")
            diff=""
            if key in compare["details"]:
                a=compare["details"]["tickparquet2/"+d][code]
                b=compare["details"]["tickparquet/"+d][code]
                check(a["null_ts"]=={"order":1,"trade":1,"quote":0} and b["day_ok"],"timestamps")
                check(all(a[k]-a["null_ts"][k]==b[k] for k in a["null_ts"]),"row counts")
                check(len(a["fingerprints"])==3 and a["fingerprints"]==b["fingerprints"],"data mismatch")
                if kind=="tickparquet2":
                    matches+=3
                diff="matched_non_null"
            samples.append(dict(day=d,source=kind,symbol=code,order=r["order"],trade=r["trade"],quote=r["quote"],
                order_first=r["ranges"].get("order",[""])[0],null_ts=sum(r["null_ts"].values()),date_ok=r["day_ok"],
                missing_order_ids=r.get("missing_order_ids",""),duplicate_order_ids=r.get("duplicate_order_ids",""),
                off_10ms=r.get("off_10ms",""),comparison=diff))
    check(matches==54,"comparison coverage")
    check(len({r["day"] for r in rows})==len(rows),"duplicate day")
    write("nas_days.csv",rows)
    write("nas_samples.csv",samples)
    candidates=[r for r in rows if r["v2"]=="footers" and r["pcf_159915"] and r["pcf_159919"]]
    check(all((r["unit_159915"],r["components_159915"],r["unit_159919"],r["components_159919"])
              ==(1000000,100,900000,300) for r in candidates),"check PCF unit or composition change")
    out=dict(sha256=hashes,calendar=summary,joint_v2_pcf=len(candidates),
             outside_previous_calendar=sum(r["day"] not in old for r in candidates),
             sample_dates=len({r["day"] for r in samples}),
             comparable_tables=matches,archive_days={k:len(v) for k,v in inv["archives"].items()})
    (HERE/"nas_verified.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    return out


if __name__=="__main__":
    print(render())
