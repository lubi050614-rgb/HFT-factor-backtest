"""Offline verification and paired account comparisons, 159915 research days only."""
import argparse
from collections import Counter
import csv
from decimal import Decimal as D
import json
from pathlib import Path
from backtest_review.direction_report import HERE, OUT as PRIOR, HORIZONS, check, digest, encode, read, dec

OUT = HERE/"account_1220"
PLAN = HERE.parent/"research-plan/ACCOUNT_PROTOCOL.md"
CAPITAL = D(10_000_000)
ARMS = ("base","delay","fresh","gap","fresh_gap","fresh_cash")
PAIRS = (("delay","base"),("fresh","delay"),("fresh","base"),("fresh_gap","fresh"),
         ("gap","base"),("fresh_gap","fresh_cash"),("fresh_cash","fresh"))
WAIT = 1_000_000
STATS = ("wait","sent","invalid","declined","gap_skip")
AMOUNTS = ("pnl","equity","fees","drawdown","cash_peak","inventory_value","pending_value",
           "reprice","peak_net","peak_gross","new_rounds","substitutions","inventory","announced")
ADDITIVE = ("pnl","fees","rounds","cr","discounts","premiums","redemptions","extras","frozen_diff",
            "sell_incomplete","risk_batches","partial_buys","not_accepted","new_rounds","substitutions","inventory","announced","rejections",*STATS,
            *[k+h for h in HORIZONS for k in ("seen_","slow_","left_")])
PEAKS = ("cash_peak","drawdown","peak_net","peak_gross")
LAST = ("inventory_value","pending_value","unconfirmed","reprice")


def accounts(data):
    old = json.loads((PRIOR/"manifest.json").read_text())
    cut = D(old["cuts"]["DISCOUNT"]["residual_ratio"])
    check(data["protocol"]==digest(PLAN) and data["code"]["backtest_review/account_run.py"]==
          digest(HERE/"account_run.py"),"changed protocol or run code")
    check(tuple(data["arms"])==ARMS and data["wait"]==WAIT and D(data["cut"])==cut,"config")
    check(len(data["blocks"])==8,"block count")
    check(old["decision"]==digest(dec.OUT/"manifest.json"),"stage one")
    check(old["files"]["replay.json"]==digest(PRIOR/"replay.json"),"stage two")
    ref = json.loads((PRIOR/"replay.json").read_text())
    check(all(data[k]==ref[k] for k in ("source","digest","trace")),"different inputs")
    opens = {(x["day"],x["arb_id"]):x for x in read(dec.OUT,"features") if x["arm"]!="dynamic"}
    outcomes = {}
    for name in ("premium.csv","discount.csv","excluded.csv"):
        check(digest(PRIOR/name)==old["files"][name],"changed outcomes")
        with (PRIOR/name).open(encoding="utf8",newline="") as file:
            for x in csv.DictReader(file):
                if x["policy"]=="original":
                    outcomes[x["day"],x["arb_id"]] = x
    dates = sum(data["blocks"],[])
    check(len(dates)==32 and set(dates)==set(data["days"])==set(ref["days"]) and
          all(d[:6] in ("202607","202608") for d in dates),"calendar")
    prior_days = {x["day"]:x for x in read(dec.TRACE,"daily") if x["arm"]!="dynamic"}
    check({d:b[0] for b in data["blocks"] for d in b}==
          {d:x["start"] for d,x in prior_days.items()},"blocks")
    daily,entries = [],[]
    for block in sorted(data["blocks"]):
        check(block==sorted(block),"block order")
        previous = dict.fromkeys(ARMS,CAPITAL)
        for day in block:
            check(set(data["days"][day])==set(ARMS),"missing account")
            for arm in ARMS:
                obj = data["days"][day][arm]
                d = dict(obj["daily"])
                for col in AMOUNTS:
                    d[col] = D(d[col])
                check(previous[arm]+d["pnl"]==d["equity"] and d["pnl"]==
                      sum(d[k] for k in ("new_rounds","inventory","announced","substitutions")),"daily equity")
                previous[arm] = d["equity"]
                if arm=="base":
                    check(all(d[k]==D(prior_days[day][k]) for k in ("pnl","equity","inventory_value")),"base daily")
                rows = obj["opens"]
                check(len(rows)==d["rounds"]==len({r["seq"] for r in rows})
                      and d["cr"]==sum(r["accepted"] for r in rows),"openings")
                stats = Counter(obj["stats"])
                timed = arm not in ("base","gap")
                if timed:
                    check(stats["wait"]==stats["invalid"]+stats["declined"]+stats["gap_skip"]+
                          stats["sent"] and stats["sent"]==len(rows),"waiting")
                else:
                    check(not stats["wait"],"unexpected delay")
                for r in rows:
                    check(r["send"]-r["trigger"]==WAIT*timed,"lookahead or wrong latency")
                    if arm=="base":
                        key = (day,r["arb_id"])
                        x,y = opens.pop(key),outcomes.pop(key)
                        check(int(x["seq"])==r["seq"] and int(x["ts"])==r["trigger"] and
                              x["direction"]==r["side"] and x["start"]==block[0] and
                              r["accepted"]==("reason" not in y),"base path")
                        if r["side"]=="DISCOUNT":
                            check(D(x["residual_ratio"])==D(r["ratio"]),"base gap")
                            if r["accepted"]:
                                check(all((D(y["left_"+h]) if y["left_"+h] else None)==
                                          (D(r["left_"+h]) if r["left_"+h] is not None else None)
                                          for h in HORIZONS),"sell timing")
                        else:
                            check(D(x["deposit"])==D(r["deposit"]) and int(x["sub_qty"])==r["forecast"] and int(y["actual_qty"])==r["actual"]
                                  and D(y["extra_deposit"])==D(r["extra"]),"base quantities")
                    if arm in ("gap","fresh_gap") and r["side"]=="DISCOUNT":
                        check(D(r["ratio"])<cut,"gap admitted")
                    entries.append(dict(start=block[0],day=day,arm=arm,**r))
                sells = [r for r in rows if r["side"]=="DISCOUNT" and r["accepted"]]
                buys = [r for r in rows if r["side"]=="PREMIUM" and r["accepted"]]
                check(len(sells)+len(buys)==d["cr"],"direction")
                d.update({k:stats[k] for k in STATS})
                d.update(premiums=len(buys),redemptions=len(sells),not_accepted=len(rows)-d["cr"],
                         extras=sum(r["actual"]>r["forecast"] for r in buys),
                         frozen_diff=sum(D(r["extra"]) for r in buys))
                for h in HORIZONS:
                    vals = [D(r["left_"+h]) for r in sells if r["left_"+h] is not None]
                    check(all(v>=0 for v in vals),"negative position")
                    d.update({"seen_"+h:len(vals),"slow_"+h:sum(v>0 for v in vals),"left_"+h:sum(vals)})
                daily.append(dict(start=block[0],day=day,arm=arm,**d))
    check(not opens and not outcomes,"missing trades")
    return daily,entries


def aggregate(rows,terminal=False):
    out = {k:sum(r[k] for r in rows) for k in ADDITIVE}
    out.update({k:max(r[k] for r in rows) for k in PEAKS})
    out.update({k:sum(r[k] for r in rows) if terminal else rows[-1][k] for k in LAST})
    out["worst_day"] = min(r["worst_day" if terminal else "pnl"] for r in rows)
    out["fee_stress"] = out["pnl"]-out["fees"]*D(".10")
    out["reference"] = out["pnl"]+out["reprice"]
    return out


def align(a,b):
    """Match identical event keys first, then closest unused same-side triggers within one second."""
    key = lambda x:(x["side"],x["seq"])
    left,right = ({key(r):r for r in rr} for rr in (a,b))
    common = left.keys() & right.keys()
    for k in common:
        check(left.pop(k)["trigger"]==right.pop(k)["trigger"],"clock drift")
    candidates = sorted((abs(x["trigger"]-y["trigger"]),i,j)
                        for i,x in left.items() for j,y in right.items() if i[0]==j[0])
    shifted = 0
    for distance,i,j in candidates:
        if distance<=10**9 and i in left and j in right:
            del left[i],right[j]
            shifted += 1
    return dict(exact=len(common),shifted=shifted,added=len(left),missed=len(right))


def contrast(a,b,blocks,days):
    gaps = [x["pnl"] for x in blocks]
    day_gaps = [x["pnl"] for x in days]
    net = a["pnl"]-b["pnl"]
    check(net==sum(gaps)==sum(day_gaps),"paired pnl")
    result = dict(pnl=net,wins=sum(v>0 for v in gaps),losses=sum(v<0 for v in gaps),
                  best_block=blocks[gaps.index(max(gaps))]["start"],ex_best=net-max(gaps),
                  best_day=days[day_gaps.index(max(day_gaps))]["day"],ex_day=net-max(day_gaps))
    for k in ("worst_day","drawdown","cash_peak","fees","reference","fee_stress","inventory_value",
              "pending_value","rounds","extras","frozen_diff","substitutions","inventory","new_rounds","announced"):
        result[k] = a[k]-b[k]
    for k in ("exact","shifted","added","missed"):
        result[k] = sum(d[k] for d in days)
    result["screen"] = (min(net,result["ex_best"],result["ex_day"],result["fee_stress"],
                            result["reference"])>0 and result["worst_day"]>=0 and result["drawdown"]<=0)
    return result

def tables(data):
    daily,entries = accounts(data)
    blocks,totals,summary,paired,delta = [],[],[],[],[]
    for a in ARMS:
        for b in sorted(data["blocks"]):
            rows = [r for r in daily if r["arm"]==a and r["day"] in b]
            blocks.append(dict(arm=a,start=b[0],end=b[-1],**aggregate(rows)))
        totals.append(dict(arm=a,**aggregate([r for r in blocks if r["arm"]==a],True)))
    lookup = {r["arm"]:r for r in totals}
    for a,b in PAIRS:
        def diff(x,y):
            return {k:x[k]-y[k] for k in ("pnl","rounds","inventory","new_rounds","announced","substitutions",
                                           "fees","inventory_value","pending_value","reprice","extras","frozen_diff")}
        def both(rows):
            return zip(*( [r for r in rows if r["arm"]==k] for k in (a,b)),strict=True)
        by_block = [dict(arm=a,ref=b,start=x["start"],**diff(x,y)) for x,y in both(blocks)]
        by_day = []
        for x,y in both(daily):
            day = x["day"]
            eq = align(*([r for r in entries if r["arm"]==k and r["day"]==day] for k in (a,b)))
            by_day.append(dict(arm=a,ref=b,start=x["start"],day=day,**diff(x,y),**eq))
        summary.append(dict(arm=a,ref=b,**contrast(lookup[a],lookup[b],by_block,by_day)))
        paired.extend(by_day)
        delta.extend(by_block)
    columns = dict.fromkeys(dict.fromkeys(k for r in entries for k in r))
    return dict(comparisons=summary,totals=totals,blocks=blocks,daily=daily,
                paired_days=paired,paired_blocks=delta,opens=[columns|r for r in entries])


def process(root=OUT,source=None):
    raw = (source or root/"replay.json").read_bytes()
    data = json.loads(raw)
    result = tables(data)
    files = {name+".csv":encode(rows) for name,rows in result.items()}
    files["replay.json"] = raw
    meta = dict(run=data["run_id"],protocol=digest(PLAN),prior=digest(PRIOR/"manifest.json"),
                files={})
    if source:
        root.mkdir(parents=True,exist_ok=True)
    for name,content in files.items():
        p = root/name
        if source:
            p.write_bytes(content)
        check(p.read_bytes()==content,name)
        meta["files"][name] = digest(p)
    manifest = root/"manifest.json"
    expected = (json.dumps(meta,sort_keys=True,indent=2)+"\n").encode()
    if source:
        manifest.write_bytes(expected)
    check(manifest.read_bytes()==expected,"manifest")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.replay:
        process(args.out,args.replay)
    for x in process(args.out)["comparisons"]:
        print(x["arm"],x["ref"],x["pnl"],x["ex_best"],x["screen"])
