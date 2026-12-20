"""Directional risk diagnostics. Offline only, from verified training summaries."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
from io import StringIO
import json
from pathlib import Path
from statistics import median

from backtest_review import decision_report as dec
from backtest_review.opportunity_report import check, digest, read

HERE = Path(__file__).resolve().parent
OUT = HERE/"direction_1219"
PLAN = HERE.parent/"research-plan/DIRECTION_PROTOCOL.md"
TRACE = HERE.parent/"outputs/trace_9d4151078cd3/summary.json"
SIZING = HERE/"phase_1217/stock_tasks.csv"
HORIZONS = ("1","5","30","60","300","end")
SIGNAL = {"DISCOUNT":"residual_ratio","PREMIUM":"new_sub_ratio"}
KEY = ("start","arm","day","arb_id")
ZERO = D(0)


def avg(vals):
    v = [D(i) for i in vals if i is not None]
    return sum(v,ZERO)/len(v) if v else None


def groups(rows, fields):
    grouped = defaultdict(list)
    for x in rows:
        grouped[tuple(x[k] for k in fields)].append(x)
    return sorted(grouped.items())


def thresholds(features):
    cuts = {}
    for direction, signal in SIGNAL.items():
        train = [x for x in features if x["arm"] in ("base","residual") and
                 x["day"].startswith("202607") and x["direction"]==direction]
        cuts[direction] = {k:median(D(x[k]) for x in train) for k in (signal,"power","old_net_ratio")}
    return cuts


def classify(x, cuts):
    side = x["direction"]
    values = cuts[side]
    signal = SIGNAL[side]
    def band(k):
        return "high" if D(x[k])>=values[k] else "low"
    return dict(**{k:x[k] for k in KEY},direction=side,month=x["day"][:6],
                policy="dynamic" if x["arm"]=="dynamic" else "original",
                edge_bp=D(x["edge_bp"]), power=D(x["power"]), old_net_ratio=D(x["old_net_ratio"]),
                factor=D(x[signal]),band=band(signal),power_band=band("power"),old_band=band("old_net_ratio"))


def match(rows):
    """Within an account/day, build pairs without using the outcome values."""
    possible = []
    for h in rows:
        if h["band"]!="high":
            continue
        for l in rows:
            if l["band"]!="low" or any(h[k]!=l[k] for k in ("start","arm","day","direction")):
                continue
            diff = [abs(h[k]-l[k])/span for k,span in
                    (("edge_bp",1),("power",1000000),("old_net_ratio",D("0.25")))]
            if max(diff)<=1:
                possible.append((sum(diff),dec.key(h),dec.key(l)))
    idx = dec.index(rows)
    used = set()
    for dist,hi,lo in sorted(possible):
        if hi not in used and lo not in used:
            used.update((hi,lo))
            yield idx[hi],idx[lo],dist


def close_marks(trace, features):
    """The first day's recorded close for the actual substituted quantities."""
    check(digest(trace)==json.loads((dec.TRACE/"manifest.json").read_text())["sources"][trace.parent.name],
          "trace source")
    raw = json.loads(trace.read_text())["days"]
    marks = []
    for x in features:
        if x["direction"]!="PREMIUM":
            continue
        arm = x["arm"] if x["arm"]!="residual" else "base"
        r = raw[x["day"]][arm]
        t, = [v for v in r["trades"] if v["arb_id"]==x["arb_id"]]
        check(str(t["start_ts"])==x["ts"] and t["direction"]==x["direction"] and t["accepted"],"entry")
        subs = [i for i in r["items"] if i["cr_id"]==t["cr_id"] and i["kind"]=="CREATE_CASH_SUB"]
        check(all(i["announced_amount"] is None and i["symbol"] in r["fresh"] and
                  D(r["marks"][i["symbol"]])>0 for i in subs),"no fresh close")
        marks.append(dict(**{k:x[k] for k in KEY},shares=sum(i["shares"] for i in subs),
                          close_value=sum((D(r["marks"][i["symbol"]])*i["shares"] for i in subs),ZERO)))
    return marks


def validated_days(run):
    dec.verify()
    prior = json.loads((dec.OUT/"replay.json").read_text())
    check(run["protocol"]==digest(PLAN) and run["code"]["backtest_review/direction_run.py"]==
          digest(HERE/"direction_run.py"),"protocol or replay changed")
    check(all(prior[k]==run[k] for k in ("source","digest","trace")),"reference")
    check(set(run["days"])==set(prior["days"]),"dates")
    for day,accounts in run["days"].items():
        old = prior["days"][day]["accounts"]
        check(accounts.keys()==old.keys() and day[:6] in ("202607","202608"),"account")
        for arm,r in accounts.items():
            check(all(r[k]==old[arm][k+"_sha"] for k in ("orders","fills")),"events")
    return run["days"]


def premium(x,y,t,mark):
    shares = int(y["actual_sub_qty"])
    delta = shares-int(x["sub_qty"])
    check(int(mark["shares"])==shares and t["forecast_qty"]==int(x["sub_qty"]) and
          delta==t["excess"]-t["reduced"] and D(t["deposit"])==D(y["actual_deposit"]),"substitution")
    actual = D(y["actual_sub_ref"])
    forecast = D(t["forecast_ref"])
    check((shares>0)==(actual>0) and (t["forecast_qty"]>0)==(forecast>0),"reference amounts")
    return dict(event=int(delta>0),forecast_qty=t["forecast_qty"],actual_qty=shares,
                excess_qty=t["excess"],reduced_qty=t["reduced"],delta_qty=delta,
                forecast_ref=forecast,actual_ref=actual,ref_error=actual-forecast,
                forecast_deposit=D(x["deposit"]),actual_deposit=D(t["deposit"]),
                extra_deposit=D(t["deposit"])-D(x["deposit"]),
                close_value=D(mark["close_value"]),cost_move=D(mark["close_value"])-actual,
                cost_move_bp=(D(mark["close_value"])-actual)*10000/D(x["basket"]))


def discount(x,t):
    check((D(t["raw_gap"])-D(t["stress"]))/D(x["basket"])==D(x["residual_ratio"]),"gap mismatch")
    start = t["initial"]
    qty,value = start["qty"],D(start["value"])
    check(qty>0 and value>0,"empty redemption")
    duration = t["completed_ns"]
    check(duration is None or duration>=0,"negative elapsed time")
    result = dict(receipt=t["receipt"],qty=qty,notional=value,raw_gap=t["raw_gap"],
                  elapsed_ms=None if duration is None else D(duration)/1000000)
    for h in HORIZONS:
        r = t[h]
        if r is not None:
            check(0<=r["qty"]<=qty and ZERO<=D(r["value"])<=value and
                  (r["qty"]==0)==(D(r["value"])==0),"residual accounting")
            done = duration is not None and (h=="end" or duration<=int(h)*10**9)
            check(done==(r["qty"]==0),"completion")
            qty,value = r["qty"],D(r["value"])
        result["qty_"+h] = qty if r else None
        result["left_"+h] = value if r else None
    check(t["end"]["qty"]==sum(t["lots"].values()),"inventory")
    result["event"] = int(result["qty_5"]>0) if t["5"] else None
    return result


def samples(raw,marks):
    days = validated_days(raw)
    features = read(dec.OUT,"features")
    cuts = thresholds(features)
    labels = dec.index(read(dec.OUT,"labels"))
    result = {"DISCOUNT":[],"PREMIUM":[]}
    discarded = []
    observed = set()
    for x in features:
        k = dec.key(x)
        y = labels[k]
        arm = x["arm"] if x["arm"]!="residual" else "base"
        row = classify(x,cuts)
        t = days[x["day"]][arm]["rounds"].get(x["arb_id"])
        if y["accepted"]=="False":
            check(t is None,"unexpected receipt")
            discarded.append(dict(**row,reason="unaccepted"))
            continue
        check(t and t["receipt"]>=int(x["ts"]),"missing or early receipt")
        observed.add((x["day"],arm,x["arb_id"]))
        result[x["direction"]].append(dict(**row,**(premium(x,y,t,marks[k])
            if x["direction"]=="PREMIUM" else discount(x,t))))
    check(observed=={(d,a,k) for d,arms in days.items() for a,r in arms.items()
                     for k in r["rounds"]},"extra receipts")
    check(len(discarded)==1 and len(result["DISCOUNT"])==413 and len(result["PREMIUM"])==129,"coverage")
    return cuts,result,discarded

def check_sizing(rows):
    info = json.loads((SIZING.parent/"manifest.json").read_text())
    check(info["files"][SIZING.name]==digest(SIZING),"stock archive")
    with SIZING.open(encoding="utf8",newline="") as f:
        old = {(r["day"],r["arb_id"]):r for r in csv.DictReader(f) if r["arm"]=="dynamic"}
    n = 0
    for row in rows:
        if row["policy"]!="dynamic":
            continue
        item = old.pop((row["day"],row["arb_id"]))
        check(int(item["start"])==row["receipt"] and int(item["qty"])==row["qty"] and
              int(item["filled"])==row["qty"]-row["qty_end"],"old sale")
        if row["qty_5"] is not None:
            check(int(item["within_5s"])==row["qty"]-row["qty_5"],"old 5s")
            n += 1
        check((D(item["completed"])/1000000 if item["completed"] else None)==row["elapsed_ms"],
              "old completion")
    check(not old,"missing old sales")
    return n


def basic(rows):
    valid = [x for x in rows if x["event"] is not None]
    v = dict(n=len(rows),days=len({x["day"] for x in rows}),observed=len(valid),
             events=sum(x["event"] for x in valid),rate=avg(x["event"] for x in valid))
    for name in ("factor","power","old_net_ratio","edge_bp"):
        v[name] = avg(x[name] for x in rows)
    return v


def group_stats(side,rows):
    summary = basic(rows)
    if side=="PREMIUM":
        for name in ("forecast_ref","actual_ref","ref_error","forecast_deposit","actual_deposit",
                     "extra_deposit","cost_move","cost_move_bp"):
            summary[name] = avg(x[name] for x in rows)
        summary.update(max_extra=max(x["extra_deposit"] for x in rows),
                       worst_cost_move=max(x["cost_move"] for x in rows),
                       worst_cost_bp=max(x["cost_move_bp"] for x in rows))
    else:
        for h in HORIZONS:
            vals = [r["left_"+h] for r in rows if r["left_"+h] is not None]
            summary["observed_"+h] = len(vals)
            summary["unsold_"+h] = sum(x>0 for x in vals)
            summary["mean_left_"+h] = avg(vals)
            summary["max_left_"+h] = max(vals,default=None)
    return summary


def effect(rows):
    means = [avg(x["gap"] for x in v) for _,v in groups(rows,["day"])]
    return dict(pairs=len(rows),days=len(means),pooled=avg(x["gap"] for x in rows),
                equal_day=avg(means),high_events=sum(x["high_event"] for x in rows),
                low_events=sum(x["low_event"] for x in rows))


def difference(hi,lo):
    if hi["rate"] is not None and lo["rate"] is not None:
        return hi["rate"]-lo["rate"]


def diagnostic(side,rows,summary,pairs,deletions,strata):
    for (policy,month),all_rows in groups(rows,("policy","month")):
        prefix = dict(direction=side,policy=policy,month=month)
        for field in ("power_band","old_band","day"):
            for (level,),vals in groups(all_rows,[field]):
                hi,lo = [basic([x for x in vals if x["band"]==band]) for band in ("high","low")]
                strata.append(dict(**prefix,field=field,level=level,high=hi["observed"],low=lo["observed"],
                                   high_rate=hi["rate"],low_rate=lo["rate"],gap=difference(hi,lo)))
        matched = []
        for hi,lo,dist in match(all_rows):
            if hi["event"] is None or lo["event"] is None:
                continue
            matched.append(dict(**prefix,day=hi["day"],arm=hi["arm"],high_id=hi["arb_id"],low_id=lo["arb_id"],
                                distance=dist,edge_diff=hi["edge_bp"]-lo["edge_bp"],
                                power_diff=hi["power"]-lo["power"],old_diff=hi["old_net_ratio"]-lo["old_net_ratio"],
                                high_event=hi["event"],low_event=lo["event"],gap=hi["event"]-lo["event"]))
        pairs.extend(matched)
        stats = effect(matched)
        def unpaired(pool):
            hi,lo = [basic([x for x in pool if x["band"]==band]) for band in ("high","low")]
            return difference(hi,lo)
        drops = []
        for day in sorted({x["day"] for x in all_rows}):
            kept = [x for x in matched if x["day"]!=day]
            e = effect(kept)
            deletions.append(dict(**prefix,excluded=day,
                raw_gap=unpaired([x for x in all_rows if x["day"]!=day]),**e))
            if len(kept)<len(matched):
                drops.append(e["equal_day"])
        minimum = min(drops) if drops and None not in drops else None
        summary.append(dict(**prefix,raw_gap=unpaired(all_rows),**stats,min_leave_day=minimum))


def tables(data,marks):
    cuts,sides,discarded = samples(data,dec.index(marks))
    n = check_sizing(sides["DISCOUNT"])
    comparisons,pairs,deletions,strata = [],[],[],[]
    output = dict(excluded=discarded)
    for side,rows in sides.items():
        output[side.lower()] = rows
        output[side.lower()+"_groups"] = [
            dict(policy=policy,month=month,band=band,**group_stats(side,vals))
            for (policy,month,band),vals in groups(rows,("policy","month","band"))]
        diagnostic(side,rows,comparisons,pairs,deletions,strata)
    for (_,policy),records in groups(comparisons,("direction","policy")):
        july,aug = sorted(records,key=lambda r:r["month"])
        positive = all(r["raw_gap"] is not None and r["raw_gap"]>0 and
                       r["equal_day"] is not None and r["equal_day"]>0 for r in (july,aug))
        eligible = positive and aug["days"]>=3 and aug["min_leave_day"] is not None and aug["min_leave_day"]>0
        july["result"] = "development"
        aug["result"] = "sensitivity_only" if policy=="dynamic" else "candidate" if eligible else "not_validated"
    output.update(comparisons=comparisons,pairs=pairs,leave_one_day=deletions,strata=strata)
    return output,dict(cuts=cuts,matched_dynamic_5s=n)


def encode(rows):
    stream = StringIO()
    w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("utf8")


def process(root,source=None):
    if source:
        data = json.loads(source.read_text(encoding="utf8"))
        marks = close_marks(TRACE,read(dec.OUT,"features"))
    else:
        data = json.loads((root/"replay.json").read_text(encoding="utf8"))
        with (root/"marks.csv").open(encoding="utf8",newline="") as f:
            marks = list(csv.DictReader(f))
    results,meta = tables(data,marks)
    files = {name+".csv":encode(rows) for name,rows in results.items()}
    files["marks.csv"] = encode(marks)
    files["replay.json"] = (source or root/"replay.json").read_bytes()
    meta.update(run=data["run_id"],protocol=digest(PLAN),decision=digest(dec.OUT/"manifest.json"),
                source_trace=data["trace"],files={})
    if source:
        root.mkdir(exist_ok=True,parents=True)
    for name,content in files.items():
        path = root/name
        if source:
            path.write_bytes(content)
        check(path.read_bytes()==content,name)
        meta["files"][name] = digest(path)
    manifest = root/"manifest.json"
    expected = (json.dumps(meta,default=str,sort_keys=True,indent=2)+"\n").encode()
    if source:
        manifest.write_bytes(expected)
    check(manifest.read_bytes()==expected,"manifest")
    return results["comparisons"]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.replay:
        process(args.out,args.replay)
    for row in process(args.out):
        print(row)
