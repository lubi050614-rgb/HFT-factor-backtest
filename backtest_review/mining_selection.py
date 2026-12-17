"""Predefined, training-only FIFO selection trial on admitted 159915 days."""
import argparse
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import ROOT, BT, RESULT, dump, sha, record
from backtest_review import mining_pilot as pilot, nas_check

CALENDAR = tuple("2026"+x for x in "0716 0717 0720 0721 0722 0724 0727 0728 0731 0810 0811 0812".split())
TRAIN, INNER = CALENDAR[:6], CALENDAR[7:9]
TEST = tuple("202608"+x for x in ("13", "14", "17", "18", "20", "21"))
BUDGET = dict(rounds=2, population_size=12, generations=2, seed=42)
ROLES = ("maker_fill_pred", "maker_filter")


def pack(path):
    record("prepare_fifo_selection", "panel", CALENDAR+TEST, budget=BUDGET)
    pilot.pack(path, TRAIN+INNER+TEST)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        z.write(__file__, "backtest_review/mining_selection.py")


def remote(tag, workspace):
    from taskbench.mining import Study, Batch, version
    from taskbench.mining_inputs import Access
    from taskbench.trial_register import ledger_path
    from hft_autofactor._locked_jsonl import locked_file, entries

    base = Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"select_[0-9a-f]{12}", tag) or ROOT != base/tag or
            not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("expected isolated dispatch")
    extra = [base/r/"hft-autofactor/.local_out/explore/holdout_locks.jsonl"
             for r in ("arb_june_1215", "arb_sep_1215", "arb_recover_1215", "arb_1215_1706")]
    for root in (Path.home()/"projects/hft-autofactor", Path.home()/"projects/ETF/hft-autofactor"):
        extra.extend(p for p in root.glob(".local_out*/explore/holdout_locks.jsonl")
                     if "daily" not in p.parent.parent.name)
    access = Access(ROOT/"features", tuple(extra))
    access.check("search", CALENDAR)
    access.check("internal", TEST)
    receipt = workspace/"outputs"/pilot.SOURCE/"summary.json"
    if sha(receipt) != pilot.RECEIPT:
        raise ValueError("unexpected source admission")
    gate = json.loads(receipt.read_text())["days"]
    out = workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    plan = dict(panel_root=str(access.panel_root), probe_root=str(ROOT/"probes"),
                panel_manifest=str(ROOT/"panels.json"), task_manifest=str(ROOT/"tasks.json"),
                initial=pilot.INITIAL, codes=[pilot.CODE], purpose="internal", gp=BUDGET,
                search_days=CALENDAR, test_days=TEST, execution=dict(entry_ms=2,ttl_s=1,target_qty=10000),
                locks=list(map(str, extra)))
    dump(out/"plan.json", dict(plan=plan, roles=ROLES, implementation=version(),
                              bundle=sha(BT/".tmp_disk/probe.zip"), receipt=pilot.RECEIPT))
    panels, tasks, models, results = {}, [], {}, {}
    for dates, purpose in ((TRAIN, "search"), (INNER, "internal"), (TEST, "internal")):
        for day in dates:
            panels[day], task = pilot.build(day, base, gate[day], access, purpose)
            tasks.append(task)
        dump(ROOT/"panels.json", panels)
        dump(ROOT/"tasks.json", tasks)
        if dates == TRAIN:
            continue
        for role in ROLES:
            study = Study(dict(plan, role=role), ROOT/role)
            if study.train_days != TRAIN or study.inner_days != INNER:
                raise ValueError("split mismatch")
            if dates == INNER:
                model = study.freeze()
                if model["proposal_validation"] != "frozen_fifo":
                    raise ValueError("proxy selection")
                models[role] = json.loads((study.folder/"frozen.json").read_text())
                dump(out/(role+"_frozen.json"), models[role])
                print("frozen", role, {k:len(v) for k,v in model["arms"].items()}, flush=True)
            else:
                results[role] = study.score()
    batch = Batch(study.source("internal", TEST))
    control = {day:df["delta_bp"].mean() for (day,),df in batch.grid.group_by("date")}
    with locked_file(ledger_path(),read_only=True) as stream:
        ledger = [r for r in entries(stream) if r and Path(r["run"]).parent == ROOT]
    summary = dict(tag=tag, plan=plan, receipt=pilot.RECEIPT, panels=panels, tasks=tasks, models=models,
                   reports=results, ledger=ledger, always_post_bp=control, bundle=sha(BT/".tmp_disk/probe.zip"))
    dump(out/"summary.json", summary)
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    lines = ["# 159915 训练期逐笔选拔", "", "六日训练，两日选拔，六日内部复核。"]
    for role, report in results.items():
        for arm, data in report["arms"].items():
            lines.append(f"- {role} {arm}  {data['summary']['new']}")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote")
    parser.add_argument("--workspace")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, Path(args.workspace))
    else:
        print(nas_check.dispatch_job("etf-srv", None, "select", "mining_selection", pack))
