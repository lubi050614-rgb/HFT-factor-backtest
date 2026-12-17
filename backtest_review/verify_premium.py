"""Verify lightweight receipts and compare activity intervals with the prediction grid."""
import csv
import json
from pathlib import Path
from statistics import median
from arbbench.protocol import ROOT, dump, sha, record
from taskbench.mining_inputs import Access
from taskbench.frozen import digest
from backtest_review import premium_study as s
from backtest_review.verify_mining import require

LATE="premdelay_c34816f8d5c5"
HASH="c7ebeb8c80f90c86062d92786329cac2d9065f00d1b54ffebdee28a451c40ed4"


def reconcile(x,y):
    # Recomputed floating sums differ in the last bit across Python versions.
    require(type(x) is type(y),"summary type")
    if isinstance(x,dict):
        require(x.keys()==y.keys(),"summary fields")
        for k in x:
            reconcile(x[k],y[k])
    elif isinstance(x,float):
        require(abs(x-y)<1e-12,"summary rounding")
    else:
        require(x==y,"summary value")


def read(run,expected):
    path=ROOT/"outputs"/run/"summary.json"
    require(sha(path)==expected,"bad report hash")
    return json.loads(path.read_text(encoding="utf8"))


def cadence(file,arm,unit):
    path=ROOT/"backtest_review"/file/"rounds.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["arm"]==arm and r["day"] in s.TEST]
    pairs=sorted((int(r["start_"+unit]),int(r["end_"+unit])) for r in rows)
    session=lambda t:(t+28800*10**9)//(43200*10**9)
    gaps=[(b-a)/1e9 for (a,_),(b,_) in zip(pairs,pairs[1:]) if session(a)==session(b)]
    require(all(a<=b for a,b in pairs) and min(gaps)>0,"round chronology")
    return dict(hash=sha(path),arm=arm,rounds=len(rows),active_days=len({r["day"] for r in rows}),
                order_log_span_median_s=median((b-a)/1e9 for a,b in pairs),
                intervals=len(gaps),median_s=median(gaps),under_30=sum(v<30 for v in gaps),
                within_30_300=sum(30<=v<=300 for v in gaps))


def compare(daily,base,new):
    def loss(r,k):
        return r["n"]*r["models"][k]["mse"]
    x=[loss(r["60"],base) for r in daily.values()]
    y=[loss(r["60"],new) for r in daily.values()]
    omit=[1-(sum(y)-b)/(sum(x)-a) for a,b in zip(x,y,strict=True)]
    return dict(mse_reduction=1-sum(y)/sum(x),wins=sum(a>b for a,b in zip(x,y,strict=True)),
                omit_one=[min(omit),max(omit)])


def verify():
    days=s.TRAIN+s.TEST
    Access(ROOT/".bench-cache/features").check("search",days)
    record("verify_premium","panel",days,report_only=True)
    gate=read(s.pilot.SOURCE,s.pilot.RECEIPT)["days"]
    result=dict(train=s.TRAIN,internal=s.TEST)
    for name,run,expected,agg in (("primary",s.PRIMARY,s.RECEIPT,s.summarize),("late",LATE,HASH,s.late_summary)):
        obj=read(run,expected)
        plan,log,r=obj["plan"],obj["journal"],obj["report"]
        require(plan["code"]==sha(Path(s.pm.__file__)) and obj["tag"]==run,"version")
        if name=="primary":
            require(digest(dict(s.PLAN,bundle=plan["bundle"],code=plan["code"]))==digest(plan),"pinned plan")
        else:
            require(plan["parent"]==s.RECEIPT and r["diag"]==result["coverage"],"same data")
        require([e["event"] for e in log]==["start","freeze","attempt","score"],"journal order")
        require(all(e["plan"]==digest(plan) and tuple(e["test"])==s.TEST and tuple(e["train"])==s.TRAIN
                    and e["purpose"]=="internal" for e in log),"calendar")
        require(all(e["model"]==digest(obj["model"]) for e in log[1:]) and
                log[-1]["report"]==digest(r) and log[2]["score_rules"]==20,"frozen rules")
        require(tuple(r["daily"])==tuple(r["decisions"])==s.TEST and tuple(r["diag"])==days,"all days")
        reconcile(r["summary"],agg(r["daily"]))
        for d,v in r["diag"].items():
            require(v["source"]==digest(gate[d]["sha256"]) and v["components"]==100 and not v["off_10ms"]
                    and v["morning_trades"]==gate[d]["replay"]["trades"] and not v["unknown_side"],d)
        for d,v in r["daily"].items():
            for h,block in v.items():
                require(50<=block["n"]<=r["diag"][d]["visible"]<=448,"label coverage")
                if name=="late":
                    require(block["n"]==result["primary"]["counts"][d][h],"same observations")
        result["coverage"]=r["diag"]
        result[name]=dict(run=run,sha256=expected,model=log[1]["model"],prior_attempts=log[2]["prior_overlapping_attempts"],
            summary=r["summary"],counts={d:{h:v["n"] for h,v in row.items()} for d,row in r["daily"].items()},
            day60={d:v["60"] for d,v in r["daily"].items()},
            differences60={b+"_vs_"+a:compare(r["daily"],a,b) for a,b in (
                ("price","book"),("book","seconds"),("seconds","fast"),("price","fast"))})
    result["cadence"]={k:cadence(k,a,u) for k,a,u in (
        ("budget_1217","residual","ns"),("phase_1217","base","ts"))}
    return result


if __name__=="__main__":
    report=verify()
    dump(Path(__file__).with_name("premium_verified.json"),report)
    print(report["cadence"],report["late"]["differences60"])
