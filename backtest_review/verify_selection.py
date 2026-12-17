"""Reconcile the FIFO experiment and the subsequent fixed-rule report from lightweight receipts."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean

from arbbench.protocol import ROOT, record, sha, dump
from taskbench.frozen import FILL, FILTER, digest
from taskbench.mining_inputs import Access
from taskbench.mining import summarize
from backtest_review.mining_selection import TRAIN, INNER, TEST, BUDGET, ROLES
from backtest_review.mining_confirm import SOURCE, HASH, DAYS, RULES, EVENTS
from backtest_review.verify_mining import require
from backtest_review import mining_pilot as pilot

FOLLOWUP = "confirm_bc642a8c1979"
RELEASE = "a6e7f724f4ca0da0f66a6c15e15f40cd8d9f03b6823b7167cf764ea5bab0e085"


def check_scores(row, rule, days, daily, n):
    require(row["rule_sha256"] == digest(rule) and set(row[daily]) == set(days), "frozen rule")
    records = list(row[daily].values())
    for d,v in row[daily].items():
        require(v["tasks"]==n[d] and v["rule_sha256"]==digest(rule), "daily rule or task count")
    for key in ("tasks","finite","positives" if rule["role"]==FILL else "posted"):
        require(sum(x[key] for x in records)==row[key],key)
    for key in (("brier",) if rule["role"]==FILL else ("all_task_delta_bp","extra_incomplete_rate")):
        weight = "finite" if key=="brier" else "tasks"
        require(isclose(row[key]*row[weight],sum(x[weight]*x[key] for x in records),abs_tol=1e-10),key)
    if rule["role"]==FILTER:
        require(isclose((row["selected_delta_bp"] or 0)*row["posted"],row["tasks"]*row["all_task_delta_bp"],
                        abs_tol=1e-10),"all-task comparison")
    if "matched_auc" in row:
        require(row["matched_pairs"]==sum(x["matched_pairs"] for x in records) and
                isclose(row["matched_auc"]*row["matched_pairs"],
                        sum(x["matched_auc"]*x["matched_pairs"] for x in records)), "stratified AUC")


def verify():
    days = TRAIN+INNER+TEST+DAYS
    Access(ROOT/".bench-cache/features").check("search", days)
    record("verify_fifo_selection","panel",days, source=SOURCE, followup=FOLLOWUP)
    first = ROOT/"outputs"/SOURCE/"summary.json"
    last = ROOT/"outputs"/FOLLOWUP/"summary.json"
    old = ROOT/"outputs"/pilot.SOURCE/"summary.json"
    require(sha(first)==HASH and sha(old)==pilot.RECEIPT, "source digests")
    a,b,prior = [json.loads(p.read_text(encoding="utf8")) for p in (first,last,old)]
    require(b["summary_sha256"]==HASH and b["implementation"]==RELEASE and a["plan"]["gp"]==BUDGET,
            "frozen experiment and version")
    tasks, replay = {}, Counter()
    for report, expected in ((a,TRAIN+INNER+TEST),(b,DAYS)):
        require(tuple(report["panels"])==expected, "partition calendar")
        for d,t in zip(expected, report["tasks"],strict=True):
            require(t["date"]==d and t["code"]==pilot.CODE and t["scheduled"]==t["valid"],"coverage")
            tasks[d]=t["valid"]
            for key in ("bbo_checked","bbo_matched","trades","engine_trades","source_volume","engine_volume"):
                value=report["panels"][d]["replay"][key]
                require(value==prior["days"][d]["replay"][key]>0,"replay")
                replay[key]+=value
    require(len(tasks)==len(days) and len(set(tasks.values()))==1,"balanced dates")
    result = dict(selection=SOURCE, confirm=FOLLOWUP, selection_hash=HASH, followup_hash=sha(last),
                  release=RELEASE, budget=BUDGET, tasks=tasks, replay=replay, roles={})
    for role in ROLES:
        packet,report = a["models"][role], a["reports"][role]
        model = packet["model"]
        require(packet["sha256"]==digest(model)==report["freeze_sha256"]==b["receipts"][role]["model"],
                "same rules across experiments")
        require(tuple(model["train_days"])==TRAIN and tuple(model["inner_days"])==INNER and
                model["implementation"]==RELEASE and model["proposal_validation"]=="frozen_fifo",
                "training protocol")
        logs=[r for r in a["ledger"] if r["role"]==role]
        require([r["event"] for r in logs]==["start","arm","arm","arm","freeze","attempt","score"]
                and logs[-1]["report"]==digest(report), "trial lifecycle")
        counts = Counter()
        arms, factors = {}, {}
        for arm, data in report["arms"].items():
            proposal=model["proposals"][arm]
            log=next(x for x in logs if x.get("arm")==arm)
            checks=proposal["checks"]
            require(log["raw_slots"]==proposal["raw_evals"]==48 and log["inner_checks"]==len(checks),
                    "actual search budget")
            passed=set()
            for check in checks:
                require(not check["proxy"] and check["validation_source"]=="frozen_fifo","proxy leakage")
                counts[check["reason"]]+=1
                if check["passed"]:
                    require(check["training_rule"]==check["fifo"]["rule_sha256"]
                            ==check["train_score"]["rule_sha256"],"rule changed on inner validation")
                    passed.add(check["training_rule"])
            require(data["summary"]==summarize(data["factors"],role), "arm summary")
            arms[arm]=dict(checks=len(checks), passed=log["passed"], weighted_trials=log["weighted_trials"],
                           new=data["summary"]["new"], expressions=[x["expression"] for x in data["factors"]
                                                                   if x["origin"]=="new"])
            for x in data["factors"]:
                check_scores(x,model["rules"][x["rule"]],TEST,"by_day",tasks)
                require(x["origin"]=="initial" or x["rule_sha256"] in passed, "undeclared candidate")
                key="auc" if role==FILL else "all_task_delta_bp"
                item=dict(score=x[key], finite=x["finite"], posted=x.get("posted"), brier=x.get("brier"),
                          decisions=x["decision_sha256"], daily={d:v[key] for d,v in x["by_day"].items()})
                require(factors.setdefault(x["rule"],item)==item,"duplicate expression disagrees across arms")
        confirm=b["scores"][role]
        require(set(confirm)==set(RULES[role]),"unexpected followup candidate")
        for expr,row in confirm.items():
            check_scores(row,model["rules"][expr],DAYS,"daily",tasks)
        result["roles"][role]=dict(model=packet["sha256"], decisions=counts, arms=arms,
                                   first_evaluation=factors, followup=confirm)
    event_rules=a["models"][FILL]["model"]["rules"][EVENTS]
    result["activity_cutoffs"]=[event_rules["knots"][i] for i in (20,80)]
    result["control"]=dict(first_days=a["always_post_bp"],first_mean=mean(a["always_post_bp"].values()),
         last_days=b["controls"], last_mean=mean(x["mean_delta_bp"] for x in b["controls"].values()))
    result["counts"]={k:v for k,v in b["receipts"][FILTER].items() if k.startswith("total_")}
    require(result["counts"]["total_raw_slots"]==288 and result["counts"]["total_inner_checks"]==125,
            "ledger totals")
    return result


if __name__=="__main__":
    data=verify()
    dump(Path(__file__).with_name("selection_verified.json"),data)
    print("verified",len(data["tasks"]),"days",sum(data["tasks"].values()),"tasks",data["counts"])
