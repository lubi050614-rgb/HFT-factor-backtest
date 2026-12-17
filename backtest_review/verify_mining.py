"""Verify lightweight receipts after the capped pilot, without reopening any market data."""
import json
import math
from pathlib import Path

from arbbench.protocol import ROOT, sha, record
from backtest_review.mining_pilot import TRAIN, TEST, RECEIPT, INITIAL, SOURCE
from taskbench.frozen import digest, FILL, FILTER
from taskbench.mining_inputs import Access

# Pin the implementation actually dispatched for this archive. A later release
# of the selection code must not be substituted for the original runtime.
PILOT_VERSION = "9fd212fb674e47561eac46bd11eb206cab3fc0bf96f1c9b403ef8d3addacdd10"


def require(ok, name):
    if not ok:
        raise ValueError("Failed frozen-task reconciliation: "+name)


def verify(folder):
    access = Access(ROOT/".bench-cache/features")
    access.check("search", TRAIN)
    access.check("internal", TEST)
    record("check_frozen_receipts", "panel", TRAIN+TEST, run=folder.name)
    summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    require(summary["receipt"] == RECEIPT and sha(ROOT/"outputs"/SOURCE/"summary.json") == RECEIPT,
            "prior admission")
    admission = json.loads((ROOT/"outputs"/SOURCE/"summary.json").read_text(encoding="utf8"))
    plan = summary["plan"]
    require(plan["initial"] == INITIAL and tuple(plan["search_days"]) == TRAIN
            and tuple(plan["test_days"]) == TEST and plan["purpose"]=="internal"
            and plan["execution"]==dict(entry_ms=2,ttl_s=1,target_qty=10000), "plan")
    require(tuple(summary["panels"]) == TRAIN+TEST, "calendar")
    receipts = {}
    for day, t in zip(TRAIN+TEST, summary["tasks"], strict=True):
        panel = summary["panels"][day]
        ref = admission["days"][day]["replay"]
        require(day == t["date"] and t["code"]=="159915" and t["scheduled"]==t["valid"]>0, day)
        for k in ("bbo_checked", "bbo_matched", "trades", "engine_trades", "source_volume", "engine_volume"):
            require(panel["replay"][k] == ref[k] > 0, day+" "+k)
        receipts[day+"/159915"] = dict(panel=panel["panel_sha256"],valid=t["valid"],**t["hashes"])
    rows = []
    for role in (FILL, FILTER):
        report = summary["reports"][role]
        packet = json.loads((folder/(role+"_frozen.json")).read_text(encoding="utf8"))
        model = packet["model"]
        require(digest(model) == packet["sha256"] == report["freeze_sha256"], "freeze hash")
        require(model["implementation"]==PILOT_VERSION and model["plan_sha256"]==digest(dict(plan,role=role)),
                "software and plan")
        require(model["training_receipts"]=={k:v for k,v in receipts.items() if k[:8] in TRAIN}
                and report["receipts"]=={k:v for k,v in receipts.items() if k[:8] in TEST}, "input hashes")
        factors = report["arms"]["fixed"]["factors"]
        require({f["name"]:f["expression"] for f in factors}==INITIAL, "factors")
        for f in factors:
            rule = model["rules"][f["rule"]]
            require(f["rule_sha256"]==digest(rule) and tuple(f["by_day"])==TEST, "rule identity")
            for d,v in f["by_day"].items():
                require(v["rule_sha256"]==f["rule_sha256"] and v["tasks"]==receipts[d+"/159915"]["valid"],
                        "daily keys")
            for key in ("tasks","finite","positives" if role == FILL else "posted"):
                require(f[key]==sum(day[key] for day in f["by_day"].values()),key)
            for metric in (("brier",) if role == FILL else ("all_task_delta_bp","extra_incomplete_rate")):
                mean = sum(day["tasks"]*day[metric] for day in f["by_day"].values())/f["tasks"]
                require(math.isclose(mean, f[metric], abs_tol=1e-12),metric)
            if role == FILTER:
                require(math.isclose(f["posted"]*f["selected_delta_bp"], f["tasks"]*f["all_task_delta_bp"]),
                        "all task denominator")
            rows.append(dict(**f, role=role, training_sign=rule["sign"] if role==FILL else None,
                             training_cuts=rule["cuts"]))
    return dict(run=folder.name, summary_sha256=sha(folder/"summary.json"), implementation=PILOT_VERSION,
                training=TRAIN, internal=TEST, source=SOURCE, receipt=RECEIPT, execution=plan["execution"],
                task_counts={k[:8]:v["valid"] for k,v in receipts.items()}, factors=rows)


if __name__ == "__main__":
    result = verify(ROOT/"outputs/mining_1295a8be1b01")
    Path(__file__).with_name("mining_verified.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["run"], "verified", sum(result["task_counts"].values()), "tasks", len(result["factors"]), "scores")
