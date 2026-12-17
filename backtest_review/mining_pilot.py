"""Capped 159915 integration check. Fixed inputs, no strategy selection or new GP search."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import AF, ROOT, BT, RESULT, record, sha, locks, dump
from backtest_review import nas_check

TRAIN = ("20260716", "20260717", "20260720", "20260721")
TEST = ("20260810", "20260811")
CODE = "159915"
SOURCE = "admit_7d8c26774b8a"
RECEIPT = "c9ff692e8f1f254f129aa88384bc2e14d54dafa5cf5cd5d991b4045a20a8e803"
INITIAL = {"touch": "oir", "depth": "wdi"}


def pack(path, days=TRAIN+TEST):
    record("prepare_frozen_tasks", "panel", days, source=SOURCE, initial=INITIAL)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for folder, names in [("arbbench", ["__init__", "protocol"]),
                              ("microbench", ["__init__", "protocol", "factors", "execution"]),
                              ("taskbench", ["__init__", "tasks", "frozen", "mining_inputs", "mining",
                                             "fifo_selection", "trial_register"]),
                              ("backtest_review", ["nas_check", "mining_pilot"])]:
            for name in names:
                src = ROOT/folder/(name+".py")
                z.write(src, src.relative_to(ROOT).as_posix())
        for src in sorted((AF/"python/hft_autofactor").rglob("*.py")):
            z.write(src, src.relative_to(AF/"python").as_posix())
        z.writestr("hft-autofactor/.local_out/explore/holdout_locks.jsonl",
                   json.dumps(dict(holdout_dates=sorted(locks())))+"\n")


def build(day, base, gate, access, purpose, *, supplement=None):
    import numpy as np
    import polars as pl
    from hft_autofactor.etfbacktest_ingest import build_day_parquet
    from hft_platform import fast_engine as fe
    from hft_platform.data import ORDER, TRADE
    from taskbench import tasks as t

    access.check(purpose, [day])
    record("build_frozen_task_day", "panel", [day], source=SOURCE, purpose=purpose)
    if gate["status"] != "verified":
        raise ValueError("unverified replay")
    symbol = CODE+".SZ"
    src = base/"arb_recover_1215/.bench-cache/arbbench/panel"/symbol/day
    subset = ROOT/"selected"/day
    subset.mkdir(parents=True)
    for table, name in (("quote","basket_quotes"), ("order","etf_order"), ("trade","etf_trade")):
        access.check(purpose, [day])
        path = src/(name+".parquet")
        if path.resolve(strict=True) != path or sha(path) != gate["sha256"][path.name]:
            raise ValueError("changed source "+str(path))
        (subset/(table+".parquet")).symlink_to(path)
    access.check(purpose, [day])
    replay = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(BT/"replay_etf.py"), str(subset), "--date", day, "--symbol", symbol]))
    for key in ("bbo_checked", "bbo_matched", "trades", "engine_trades", "source_volume", "engine_volume"):
        if replay[key] != gate["replay"][key] or replay[key] <= 0:
            raise ValueError("replay mismatch "+key)
    access.check(purpose, [day])
    panel = build_day_parquet(subset, ROOT/"features", instruments=[CODE])
    df = pl.read_parquet(panel).sort("ts_ms")
    if set(df["date"]) != {day} or set(df["instrument"]) != {CODE}:
        raise ValueError("wrong panel")
    tape = []
    for table, cols in (("order", ORDER), ("trade", TRADE)):
        access.check(purpose, [day])
        frame = (pl.scan_parquet(subset/(table+".parquet")).filter(pl.col("wind_code")==symbol)
                 .select(pl.col("ts").dt.timestamp("ns"), *cols).collect())
        tape.append({c:frame[c].to_numpy() for c in frame.columns})
    data = fe._encode(*tape, np.empty((0,2),np.int64))
    t.check_day(data,day)
    ms = df["ts_ms"].to_numpy()[t.probes(df)].astype(np.int64)
    visible = t.midnight(day)+ms*t.MS
    b, values = t.local_features(data,visible)
    keep = np.isfinite(b[:,0]) & (b[:,0]>20)
    ids = [f"{day}-{CODE}-{stamp}" for stamp in ms[keep]]
    features = pl.DataFrame(dict(task_id=ids, ts_ms=ms[keep], visible_exch_ns=visible[keep],
                                 **{k:a[keep] for k,a in values.items()})).fill_nan(None)
    pairs, _ = t.labels(data,visible[keep]+t.FEED,b[keep,:2].astype(np.int64),t.MAIN,ids)
    if supplement is not None:
        access.check(purpose, [day])
        supplement(day, data, df, visible[keep], b[keep], features, pairs)
    folder = ROOT/"probes"/day/CODE
    folder.mkdir(parents=True)
    hashes = {}
    for name, frame in (("features",features), ("pairs",pairs)):
        dest = folder/(name+".parquet")
        frame.write_parquet(dest)
        hashes[name] = sha(dest)
    print(day, df.height, len(ids), "tasks", flush=True)
    return dict(panel_sha256=sha(panel), rows=df.height, replay=replay), dict(
        code=CODE, date=day, valid=len(ids), scheduled=len(ms), hashes=hashes)


def remote(tag, workspace):
    from taskbench.mining import Study
    from taskbench.mining_inputs import Access
    base = Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"mining_[0-9a-f]{12}", tag) or ROOT != base/tag or
            not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("expected isolated capped run")
    receipt = workspace/"outputs"/SOURCE/"summary.json"
    if sha(receipt) != RECEIPT:
        raise ValueError("unexpected admission digest")
    gate = json.loads(receipt.read_text())["days"]
    extra = [base/r/"hft-autofactor/.local_out/explore/holdout_locks.jsonl"
             for r in ("arb_june_1215", "arb_sep_1215", "arb_recover_1215", "arb_1215_1706")]
    for root in (Path.home()/"projects/hft-autofactor", Path.home()/"projects/ETF/hft-autofactor"):
        extra.extend(p for p in root.glob(".local_out*/explore/holdout_locks.jsonl")
                     if "daily" not in p.parent.parent.name)
    access = Access(ROOT/"features", tuple(extra))
    access.check("search", TRAIN)
    access.check("internal", TEST)
    out = workspace/"outputs"/tag
    out.mkdir(exist_ok=False)
    plan = dict(panel_root=str(access.panel_root), probe_root=str(ROOT/"probes"),
                panel_manifest=str(ROOT/"panels.json"), task_manifest=str(ROOT/"tasks.json"),
                initial=INITIAL, codes=[CODE], purpose="internal", search_days=TRAIN, test_days=TEST,
                execution=dict(entry_ms=2, ttl_s=1, target_qty=10000), locks=list(map(str, extra)))
    panels, tasks, reports = {}, [], {}
    roles = ("maker_fill_pred", "maker_filter")
    for purpose, days in (("search", TRAIN), ("internal", TEST)):
        for d in days:
            panels[d], task = build(d, base, gate[d], access, purpose)
            tasks.append(task)
        dump(ROOT/"panels.json", panels)
        dump(ROOT/"tasks.json", tasks)
        for role in roles:
            study = Study(dict(plan, role=role), ROOT/role)
            if purpose == "search":
                model = study.freeze()
                print(role, "frozen", list(model["rules"]), flush=True)
                if len(model["rules"]) != len(INITIAL):
                    raise ValueError("incomplete initial pool")
                dump(out/(role+"_frozen.json"), json.loads((study.folder/"frozen.json").read_text()))
            else:
                reports[role] = study.score()
    summary = dict(tag=tag, plan=plan, source=SOURCE, receipt=RECEIPT, panels=panels, tasks=tasks,
                   reports=reports, bundle=sha(BT/".tmp_disk/probe.zip"))
    dump(out/"summary.json", summary)
    (out/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    lines = ["# 159915 训练期冻结规则检查", "", "仅用于流程验收。固定 1 万份卖出任务，与完整套利账户分开。"]
    for role, report in reports.items():
        for item in report["arms"]["fixed"]["factors"]:
            lines.append(f"- {role} {item['name']}  {item.get('auc',item.get('all_task_delta_bp')):.6f}")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--remote")
    p.add_argument("--workspace")
    a = p.parse_args()
    if a.remote:
        remote(a.remote, Path(a.workspace))
    else:
        dest, run = nas_check.dispatch_job("etf-srv", None, "mining", "mining_pilot", pack)
        print(dest, run)
