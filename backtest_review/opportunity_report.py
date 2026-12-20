"""Stage 2 portable archive. No market data, simulated rejected trades or strategy fits."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"opportunities_1218"
TRACE = HERE/"trace_1218"
POST = ("accepted","fills","rejects","actual_sub_qty","actual_sub_ref","actual_deposit","marked_open_day")


def check(test,detail):
    if not test:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root,name):
    p = root/(name+".csv")
    expected = json.loads((root/"manifest.json").read_text(encoding="utf8"))["tables"][p.name]
    check(digest(p)==expected,p)
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def episode_key(row):
    return row["day"],row["arm"],row["direction"],int(row["episode"])


def save(raw,verified,out):
    data,idx = [json.loads(p.read_text(encoding="utf8")) for p in (raw,verified)]
    check(idx["ref"]==dict(source=data["run_id"],digest=digest(raw)),"detached readback")
    first = json.loads((TRACE/"manifest.json").read_text(encoding="utf8"))
    check(data["ref"]==first["sources"]["trace_9d4151078cd3"],"prior replay")
    check(set(idx["days"])==set(data["days"]),"dates")
    keys = {(r["day"],r["arm"]):r["start"] for r in read(TRACE,"daily")}
    tables = defaultdict(list)
    for day,row in sorted(data["days"].items()):
        check(day[:6] in ("202607","202608"),day)
        groups = defaultdict(list)
        for ep in idx["days"][day]:
            groups[ep["arm"],ep["direction"]].append(ep)
        for mode,r in row["arms"].items():
            arm = "residual" if (day,"residual") in keys and mode=="base" else mode
            key = dict(start=keys[day,arm],day=day,arm=arm)
            d = r["daily"]
            tables["accounts"].append(dict(**key,events=r["events"],orders=d["orders"],fills=d["fills"],
                rounds=d["rounds"],cr=d["cr"],equity=d["equity"],pnl=d["pnl"],
                orders_sha=r["orders_sha"],fills_sha=r["fills_sha"]))
            for direction,side in row["sides"].items():
                eps = groups[mode,direction]
                unused = Counter()
                for e in eps:
                    tables["episodes"].append(dict(**key,**{k:v for k,v in e.items() if k!="arm"}))
                    if not e["opens"]:
                        unused[e["first_reason"]] += 1
                for reason,n in sorted(side["reasons"].get(mode,{}).items()):
                    tables["reasons"].append(dict(**key,direction=direction,reason=reason,
                        updates=n,first=side["first"].get(mode,{}).get(reason,0),never_opened_first=unused[reason]))
                eligible = [e for e in eps if e["before_cutoff"]]
                tables["daily"].append(dict(**key,direction=direction,callbacks=row["callbacks"],
                    updates=side["updates"],episodes=side["episodes"],before_cutoff=len(eligible),
                    taken=side["taken"].get(mode,0),opens=sum(e["opens"] for e in eps),
                    missing_at_first=sum(e["first_short_qty"]>0 for e in eligible),
                    first_with_sub=sum(e["first_new_sub"]>0 for e in eligible)))
            for t in r["opens"]:
                tables["triggers"].append(dict(**key,**{k:v for k,v in t.items() if k not in POST}))
                post = {k:t[k] for k in POST}
                post["rejects"] = json.dumps(post["rejects"],sort_keys=True)
                tables["outcomes"].append(dict(**key,arb_id=t["arb_id"],seq=t["seq"],**post))
        for label,stats in sorted(row["files"].items()):
            tables["files"].append(dict(day=day,kind=label,**stats))
        for direction,v in row["sides"].items():
            for band,n in sorted(v["bands"].items()):
                tables["bands"].append(dict(day=day,direction=direction,band=band,updates=n))
    out.mkdir(exist_ok=True,parents=True)
    info = dict(sources={data["run_id"]:digest(raw),idx["run_id"]:digest(verified)},
                code={k:v for k,v in data["code"].items() if k.startswith("backtest_review/opportunity")},
                cli=idx["cli"],verify_code=idx["code"],trace=data["ref"],tables={})
    for name,rows in tables.items():
        p = out/(name+".csv")
        with p.open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        info["tables"][p.name] = digest(p)
    (out/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8",newline="\n")


def verify(root=OUT):
    accts = read(root,"accounts")
    daily = read(root,"daily")
    triggers = read(root,"triggers")
    outcomes = read(root,"outcomes")
    eps = read(root,"episodes")
    bands = read(root,"bands")
    files = read(root,"files")
    reasons = read(root,"reasons")
    prior = {(r["day"],r["arm"]):r for r in read(TRACE,"daily")}
    old = {(r["opened"],r["arm"],r["arb_id"]):r for r in read(TRACE,"rounds")}
    check(len(accts)==len(prior)==54 and {(r["day"],r["arm"]) for r in accts}==set(prior),"accounts")
    check(len(triggers)==len(outcomes)==len(old)==543 and len(daily)==108,"counts")
    check(all(k not in triggers[0] for k in POST),"future labels")
    subs = defaultdict(Counter)
    for i in read(TRACE,"settlements"):
        if i["kind"].endswith("_CASH_SUB"):
            subs[i["opened"],i["arm"],i["arb_id"]].update(
                actual_sub_qty=int(i["shares"]),actual_sub_ref=D(i["reference"]),actual_deposit=D(i["frozen"]))
    by_ep = {episode_key(e):e for e in eps}
    check(len(by_ep)==len(eps),"duplicate episode")
    opened,seen,totals = Counter(),set(),defaultdict(Counter)
    for r,o in zip(triggers,outcomes,strict=True):
        k = r["day"],r["arm"],r["arb_id"]
        check(k not in seen and all(r[f]==o[f] for f in ("day","start","arm","arb_id","seq")),"opening join")
        seen.add(k)
        prior_round = old[k]
        check(r["direction"]==prior_round["direction"] and r["ts"]==prior_round["start_ns"]
            and D(o["marked_open_day"])==D(prior_round["open_day_pnl"])
            and (o["accepted"]=="True")==bool(prior_round["cr_id"]),"origin")
        check(D(r["edge"])*10000>=D(r["threshold_bp"])*D(r["basket"]) and
              int(r["depth"])>=1000000 and bool(int(r["old_unpriced"]))==(not r["old_sub"]),"threshold")
        if prior_round["cr_id"]:
            for f in ("actual_sub_qty","actual_sub_ref","actual_deposit"):
                check(D(o[f])==subs[k][f],(k,f))
        else:
            check(not o["actual_sub_qty"],"no CR")
        ek = episode_key(r)
        e = by_ep[ek]
        check(int(e["first_seq"])<=int(r["seq"])<=int(e["last_seq"]) and
              int(e["first_ts"])<=int(r["ts"])<=int(e["last_ts"]),"event range")
        if not opened[ek]:
            check(e["opened_at"]==r["ts"],"first opening")
        opened[ek] += 1
        totals[k[:2]].update(rounds=1,fills=int(o["fills"]),cr=int(o["accepted"]=="True"))
    for r in accts:
        k = r["day"],r["arm"]
        check(all(D(r[f])==D(prior[k][f]) for f in ("pnl","equity")) and
              all(int(r[f])==totals[k][f] for f in ("rounds","fills","cr")),"account rollup")
    groups = defaultdict(Counter)
    first,unused = Counter(),Counter()
    for ek,e in by_ep.items():
        n = int(e["opens"])
        check(opened[ek]==n and int(e["last_seq"])-int(e["first_seq"])+1==int(e["updates"]),"event chain")
        check(bool(e["opened_at"])==bool(n) and (not n or int(e["before_cutoff"])>0),"post-cutoff")
        key = ek[:3]
        before = int(e["before_cutoff"])>0
        groups[key].update(episodes=1,updates=int(e["updates"]),opens=n,taken=int(n>0),before_cutoff=int(before),
                           missing_at_first=int(before and int(e["first_short_qty"])>0),
                           first_with_sub=int(before and D(e["first_new_sub"])>0))
        first[key,e["first_reason"]]+=1
        unused[key,e["first_reason"]]+=int(n==0)
    reasons_count = Counter()
    for r in reasons:
        k = r["day"],r["arm"],r["direction"]
        label = k,r["reason"]
        check(first[label]==int(r["first"]) and unused[label]==int(r["never_opened_first"]),"reason")
        reasons_count[k]+=int(r["updates"])
    by_file = {(r["day"],r["kind"]):int(r["rows"]) for r in files}
    check(len(by_file)==len(files)==64,"archives")
    samples,decisions = Counter(),Counter()
    for r in bands:
        samples[r["day"],r["direction"]]+=int(r["updates"])
    for r in daily:
        k = r["day"],r["arm"],r["direction"]
        check(all(int(r[f])==groups[k][f] for f in ("episodes","updates","opens","taken","before_cutoff",
            "missing_at_first","first_with_sub")) and reasons_count[k]==int(r["updates"]),"episode total")
        check(samples[k[0],k[2]]==int(r["callbacks"])==by_file[k[0],"market"],"callbacks")
        decisions[k[0]]+=int(r["updates"])
    check(all(decisions[d]==by_file[d,"decisions"] for d,arm in prior),"decisions")
    return dict(days=len(decisions),accounts=len(accts),opens=len(seen),
                callbacks=sum(n for (d,k),n in by_file.items() if k=="market"),decisions=sum(decisions.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,nargs=2)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.inputs:
        save(*args.inputs,args.out)
    print(verify(args.out))
