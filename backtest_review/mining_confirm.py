"""Training-only follow-up. Reuse two frozen winners and their pre-existing controls, no fit."""
import argparse
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import polars as pl

from arbbench.protocol import ROOT, BT, RESULT, dump, sha, record
from backtest_review import mining_pilot as pilot, nas_check
from taskbench import frozen
from taskbench.mining import Batch, Study, version
from taskbench.trial_register import register

SOURCE = "select_bbc53afb9eb9"
HASH = "80ca8d340936f235f7a73c5ad39637b6d878af4014b8d416ada7933d1e197bf1"
DAYS = ("20260824", "20260825", "20260828", "20260831")
EVENTS = "book_event_intensity_60s"
POST = "ts_rank(oir, 10)"
RULES = {frozen.FILL: (EVENTS, "oir", "wdi"), frozen.FILTER: (POST,)}


def pack(path):
    record("fifo_followup", "panel", DAYS, source=SOURCE, rules=RULES)
    pilot.pack(path, DAYS)
    with ZipFile(path,"a",compression=ZIP_DEFLATED) as z:
        z.write(__file__, "backtest_review/mining_confirm.py")


def matched_auc(table, rule):
    # Within date, half-hour and spread, weight by comparable positive-negative pairs.
    pairs, total = 0, 0.
    df = table.with_columns(period=pl.col("ts_ms")//1800000).filter(pl.col("signal").is_finite())
    for _,g in df.group_by("date", "period", "l3_spread_ticks"):
        y = g["maker_qty"].to_numpy() > 0
        count = int(y.sum()) * (len(y)-int(y.sum()))
        if count:
            pairs += count
            total += count * frozen.auc(rule.sign*g["signal"].to_numpy(), y)
    return dict(matched_auc=total/pairs if pairs else None, matched_pairs=pairs)


def control(frame):
    n = frame.height
    return dict(tasks=n, fills=int((frame["maker_qty"]>0).sum()),
                mean_delta_bp=float(frame["delta_bp"].mean()) if n else None,
                incomplete_post=int((frame["policy_left"]>0).sum()),
                incomplete_ioc=int((frame["base_left"]>0).sum()))


def compare(batch, source):
    scores = {}
    for role, expressions in RULES.items():
        packet = source["models"][role]
        model = packet["model"]
        if frozen.digest(model)!=packet["sha256"] or model["implementation"]!=version():
            raise ValueError("changed training artifact")
        scores[role] = {}
        for expr in expressions:
            rule = frozen.Frozen.restore(model["rules"][expr])
            table = batch.table(expr)
            def stats(df):
                m = frozen.evaluate(rule, df)
                if role == frozen.FILL:
                    m.update(matched_auc(df, rule))
                if expr == EVENTS:
                    m.update(low=control(df.filter(pl.col("signal")<=rule.knots[20])),
                             high=control(df.filter(pl.col("signal")>=rule.knots[80])))
                return m
            scores[role][expr] = dict(**stats(table), daily={
                d:stats(table.filter(pl.col("date")==d)) for d in DAYS})
    return scores


def remote(tag, workspace):
    base = Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"confirm_[0-9a-f]{12}", tag) or ROOT != base/tag or
            not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("expected isolated dispatch")
    path = workspace/"outputs"/SOURCE/"summary.json"
    receipt = workspace/"outputs"/pilot.SOURCE/"summary.json"
    if sha(path)!=HASH or sha(receipt)!=pilot.RECEIPT:
        raise ValueError("different admission or experiment")
    source = json.loads(path.read_text())
    gate = json.loads(receipt.read_text())["days"]
    prior = source["plan"]
    if min(DAYS) <= max(prior["test_days"]):
        raise ValueError("not forward in time")
    plan = dict(prior, test_days=DAYS, panel_root=str(ROOT/"features"), probe_root=str(ROOT/"probes"),
                task_manifest=str(ROOT/"tasks.json"), panel_manifest=str(ROOT/"panels.json"),
                followup_of=HASH, frozen_subset=RULES)
    out = workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    dump(out/"plan.json", dict(plan=plan, implementation=version(), bundle=sha(BT/".tmp_disk/probe.zip")))
    studies = {role:Study(dict(plan,role=role),ROOT/role) for role in RULES}
    receipts = {}
    for role,study in studies.items():
        receipts[role] = register("attempt", study, model=source["models"][role]["sha256"],
                                  score_rules=len(RULES[role]), source=SOURCE)
    record("confirm_frozen_tasks", "panel", DAYS, source=SOURCE, rules=RULES)
    panels, tasks = {}, []
    for d in DAYS:
        panels[d], task = pilot.build(d,base,gate[d],study.access,"internal")
        tasks.append(task)
    dump(ROOT/"panels.json",panels)
    dump(ROOT/"tasks.json",tasks)
    batch = Batch(study.source("internal",DAYS))
    scores = compare(batch,source)
    controls = {d:control(batch.grid.filter(pl.col("date")==d)) for d in DAYS}
    for role,study in studies.items():
        register("score",study,model=source["models"][role]["sha256"],report=frozen.digest(scores[role]))
    result = dict(tag=tag,source=SOURCE,summary_sha256=HASH,panels=panels,tasks=tasks,controls=controls,
                  scores=scores,receipts=receipts,implementation=version(),bundle=sha(BT/".tmp_disk/probe.zip"))
    dump(out/"summary.json", result)
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    (out/"report.md").write_text("# 159915 训练内后续四日复核\n\n沿用原始训练包，没有重新拟合。\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    args=parser.parse_args()
    if args.remote:
        remote(args.remote,Path(args.workspace))
    else:
        print(nas_check.dispatch_job("etf-srv",None,"confirm","mining_confirm",pack))
