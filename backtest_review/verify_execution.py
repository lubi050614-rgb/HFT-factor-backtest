"""Reconcile the two pinned execution receipts without loading any tick data."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean

from arbbench.protocol import ROOT, dump, record, sha
from backtest_review import execution_attribution as audit, execution_study as study, mining_pilot
from backtest_review.verify_mining import require
from taskbench import execution_value as ev
from taskbench.frozen import FILL, digest
from taskbench.mining_inputs import Access

WAIT = "waitaudit_2f156720fe0e"
HASH = "fe048629392879324ffe6c64a518c63f8ea7bfef48e87b89764a118ff6d990ad"


def near(a,b,key):
    require(isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),key)


def receipt(run,expected):
    path=ROOT/"outputs"/run/"summary.json"
    require(sha(path)==expected,"receipt "+run)
    return json.loads(path.read_text(encoding="utf8"))


def journal(report,days,model,results,rules):
    log=report["journal"]
    require([e["event"] for e in log]==["start","freeze","attempt","score"],"event order")
    require(all(e["plan"]==digest(report["plan"]) and tuple(e["test"])==days and
                tuple(e["train"])==study.TRAIN and e["purpose"]=="internal" for e in log),"plan")
    require(all(e["model"]==model for e in log[1:]) and log[-1]["report"]==digest(results),"freeze")
    require(log[1]["rules"]==log[2]["score_rules"]==rules,"rule count")
    return dict(run=report["tag"],plan=log[0]["plan"],model=model,scores=log[-1]["report"],
                prior_attempts=log[2]["prior_overlapping_attempts"],rules=rules)


def check_block(size,block,days):
    n=block["tasks"]
    require(n==sum(day["tasks"] for day in days),"coverage")
    for key,p in block["policy"].items():
        rows=[d["policy"][key] for d in days]
        for k in ("posted","filled","full_maker","maker_qty","unfinished","remaining","move5_n"):
            require(p[k]==sum(x[k] for x in rows),k)
        for k in ("delta_bp","adjusted_bp","wait_bp","passive_bp"):
            near(p[k],sum(x[k]*d["tasks"] for x,d in zip(rows,days,strict=True))/n,k)
        near((p["move5_bp"] or 0)*p["move5_n"],sum((x["move5_bp"] or 0)*x["move5_n"] for x in rows),"mark")
        near(p["delta_bp"],p["wait_bp"]+p["passive_bp"],"unadjusted split")
        diff=p["remaining"]-block["policy"]["ioc"]["remaining"]
        near(p["adjusted_bp"],p["delta_bp"]-ev.PENALTY*diff/(size*n),"incremental risk")
    for key,p in block["matched"].items():
        rows=[day["matched"][key] for day in days]
        for k in ("pairs","covered"):
            require(p[k]==sum(x[k] for x in rows),k)
        near(p["auc"]*p["pairs"],sum(x["pairs"]*(x["auc"] or 0) for x in rows),"matched AUC")
    # Pooled prediction AUC includes cross-day pairs, so it is not additive.
    for key,p in block["prediction"].items():
        for k in ("brier","mean_p"):
            near(p[k],sum(day["tasks"]*day["prediction"][key][k] for day in days)/n,k)


def check_wait(size,row,report):
    n=row["tasks"]
    policies=row["policy"]
    base=policies["ioc"]
    for key,a in report["actions"].items():
        p=policies[key]
        require(a["posted"]==p["posted"],"same post count")
        for k in ("post","wait"):
            risk=a[k]
            require(risk["unfinished"]==base["unfinished"]+risk["new_misses"]-risk["rescued"],"unfinished")
            require(risk["remaining"]==base["remaining"]+risk["worse_qty"]-risk["saved_qty"],"share balance")
            if k=="post":
                require(all(risk[t]==p[t] for t in ("unfinished","remaining")),"same post inventory")
            raw=p["delta_bp" if k=="post" else "wait_bp"]
            near(a[k+"_adjusted_bp"],raw-ev.PENALTY*(risk["remaining"]-base["remaining"])/(size*n),k)
        near(a["extra_bp"],p["adjusted_bp"]-a["wait_adjusted_bp"],"post vs wait")
        near(a["extra_bp"],sum(a[k+"_bp"] for k in ("fill","reject","miss")),"conditional spread")
    bands=report["bands"].values()
    require(sum(b["tasks"] for b in bands)==n,"all bands")
    for k in ("filled","maker_qty","move5_n"):
        require(sum(b[k] for b in bands)==policies["always"][k],"band "+k)
    near(sum(b["tasks"]*(b["adjusted_bp"] or 0) for b in bands)/n,policies["always"]["adjusted_bp"],"bands")
    added,removed=(report["switches"][k] for k in ("added","removed"))
    require(added["tasks"]-removed["tasks"]==policies["activity"]["posted"]-policies["control"]["posted"],
            "action switches")
    near((added["tasks"]*(added["adjusted_bp"] or 0)-removed["tasks"]*(removed["adjusted_bp"] or 0))/n,
         policies["activity"]["adjusted_bp"]-policies["control"]["adjusted_bp"],"switch contribution")


def differences(values):
    # Equal task counts checked before averaging by day. Sensitivity only.
    loo=[(sum(values)-v)/(len(values)-1) for v in values]
    return dict(mean=mean(values),positive_days=sum(v>0 for v in values),drop_one=[min(loo),max(loo)])


def analyze(size,score,wait,checks,tasks):
    require(tuple(score["daily"])==study.TEST and tuple(wait["daily"])==study.AUG,"daily calendar")
    require(all(s["tasks"]==tasks[d] for d,s in score["daily"].items()),"daily coverage")
    for name,days in study.BLOCKS.items():
        check_block(size,score["blocks"][name],[score["daily"][d] for d in days])
    aug=score["august"]
    check_block(size,aug,[score["daily"][d] for d in study.AUG])
    check_wait(size,aug,wait["august"])
    daily={}
    for d in study.AUG:
        row=score["daily"][d]
        require(checks[d][str(size)]==row["decision_hash"],"paired decisions")
        r=wait["daily"][d]
        check_wait(size,row,r)
        daily[d]=dict(adjusted_bp={k:v["adjusted_bp"] for k,v in row["policy"].items()},
                      auc_change=row["prediction"]["activity"]["auc"]-row["prediction"]["control"]["auc"],
                      post_vs_wait={k:v["extra_bp"] for k,v in r["actions"].items()},
                      control_remaining_change=row["policy"]["control"]["remaining"]-row["policy"]["ioc"]["remaining"],
                      decision=row["decision_hash"])
    stats={}
    for a,b in (("control","always"),("activity","always"),("activity","control"),("control","ioc")):
        stats[a+"_minus_"+b]=differences([r["adjusted_bp"][a]-r["adjusted_bp"][b] for r in daily.values()])
    for name in ev.VARIANTS:
        stats[name+"_minus_wait"]=differences([r["post_vs_wait"][name] for r in daily.values()])
        near(stats[name+"_minus_wait"]["mean"],wait["august"]["actions"][name]["extra_bp"],"daily post")
    p=aug["policy"]
    gates={}
    for name in ev.VARIANTS:
        v=p[name]
        gates[name]=dict(original_gate=v["adjusted_bp"]>max(p["always"]["adjusted_bp"],p["ioc"]["adjusted_bp"])
                         and v["unfinished"]<=p["ioc"]["unfinished"],
                         extra_remaining=v["remaining"]-p["ioc"]["remaining"],
                         raw_advantage_over_always=v["delta_bp"]-p["always"]["delta_bp"])
    return dict(august=aug,attribution=wait["august"],gates=gates,differences=stats,daily=daily)


def verify():
    days=study.TRAIN+study.TEST
    Access(ROOT/".bench-cache/features").check("search",days)
    record("verify_paired_execution","panel",days,report_only=True)
    first=receipt(audit.PARENT,audit.RECEIPT)
    second=receipt(WAIT,HASH)
    require(first["tag"]==audit.PARENT and second["tag"]==WAIT and second["plan"]["parent"]==audit.RECEIPT,
            "lineage")
    require(digest(first["plan"])==digest(dict(**study.PLAN,bundle=first["plan"]["bundle"],
            code=sha(Path(ev.__file__)))),"model release")
    model=digest(first["models"])
    require(second["plan"]["model"]==model and tuple(second["plan"]["dates"])==study.AUG,"frozen parent")
    a=journal(first,study.TEST,model,first["scores"],4)
    b=journal(second,study.AUG,model,second["results"],6)
    gate=receipt(mining_pilot.SOURCE,mining_pilot.RECEIPT)["days"]
    replay=Counter()
    prior=[receipt(k,v) for k,v in study.OLD.items()]
    require(first["panels"]=={d:v for r in prior for d,v in r["panels"].items()},"previous replay")
    require(first["tasks"]=={t["date"]:t["valid"] for r in prior for t in r["tasks"]}==dict.fromkeys(days,946),
            "balanced partition")
    for d in days:
        v=first["panels"][d]["replay"]
        require(set(first["files"][d])=={"decision.parquet","10000.parquet","1000000.parquet"},"paired sizes")
        for x,y in (("bbo_checked","bbo_matched"),("trades","engine_trades"),("source_volume","engine_volume")):
            require(v[x]==v[y]==gate[d]["replay"][x]==gate[d]["replay"][y]>0,"replay "+x)
            replay[x]+=v[x]
    knots=prior[0]["models"][FILL]["model"]["rules"][ev.ACTIVITY]["knots"]
    require(tuple(second["plan"]["cuts"])==audit.CUTS==(knots[20],knots[80]),"prior bands")
    blocks=first["scores"]["10000"]["blocks"]
    near(blocks["aug_first"]["policy"]["always"]["delta_bp"],mean(prior[0]["always_post_bp"].values()),"first")
    near(blocks["aug_last"]["policy"]["always"]["delta_bp"],
         mean(r["mean_delta_bp"] for r in prior[1]["controls"].values()),"last")
    last=blocks["aug_last"]["matched"]["clock_spread"]
    require(last["pairs"]==33682,"old matched pairs")
    near(last["auc"],.5631197672347248,"old matched AUC")
    scores={str(s):analyze(s,first["scores"][str(s)],second["results"][str(s)],second["checks"],first["tasks"])
            for s in study.SIZES}
    return dict(primary=a,followup=b,receipts=[audit.RECEIPT,HASH],replay=replay,train=study.TRAIN,
                primary_days=study.AUG,penalty=ev.PENALTY,cuts=audit.CUTS,sizes=scores)


if __name__=="__main__":
    report=verify()
    dump(Path(__file__).with_name("execution_verified.json"),report)
    for key,value in report["sizes"].items():
        print(key,value["gates"],value["differences"])
