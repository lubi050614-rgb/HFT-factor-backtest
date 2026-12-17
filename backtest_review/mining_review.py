"""Reproduce mining audit observations. Only fabricated parquet in a temporary directory.
Run from workspace root. --reports adds the existing registry and admitted July/August summaries.
"""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT), str(ROOT / "hft-autofactor/python")]
import numpy as np
import polars as pl
from hft_autofactor.explore import runner
from hft_autofactor.explore.gp import dag_ab_benchmark as ab, engine, orchestrator as orch
from hft_autofactor.explore.gp.probe_adapter import ExternalProbeAdapter
from hft_autofactor.explore.layout import panel_path

DAYS = [f"200101{i:02}" for i in range(1, 11)]
A, B = DAYS[:2]
X = np.arange(100, dtype=float)


def panel(day):
    return pl.DataFrame(dict(date=[day]*100, instrument=["159915.SZ"]*100,
                             ts_ms=np.arange(100), signal=X))


def fixture(root, day, flip=False, duplicate=False):
    dest = root/day/"159915"
    dest.mkdir(parents=True)
    ids = [f"{day}-{i}" for i in range(100)]
    delta = (X - 49.5) * (-1 if flip else 1) / 10
    pl.DataFrame(dict(task_id=ids, ts_ms=np.arange(100), l3_spread_ticks=1,
                      l3_imb=0.)).write_parquet(dest/"features.parquet")
    pairs = pl.DataFrame(dict(task_id=ids, entry_ms=2, ttl_s=1, target_qty=10000,
                              maker_qty=10000*(delta > 0), policy_left=0, base_left=0,
                              delta_bp=delta, passive_vs_wait_bp=np.maximum(delta, 0), marked=False))
    if duplicate:
        pairs = pl.concat([pairs, pairs.head(1)])
    pairs.write_parquet(dest/"pairs.parquet")
    return delta


def adapter(root, role, days, **kwargs):
    return ExternalProbeAdapter(root, role, allowed_train_dates=days, source="taskbench",
                                entry_ms=2, ttl_s=1, target_qty=10000, **kwargs)


def reversal(root, cfg):
    fixture(root, A)
    dev_delta = fixture(root, B, flip=True)
    output = {}
    for role, metric in (("maker_fill_pred", "fill_auc"), ("maker_filter", "delta_bp")):
        train = adapter(root, role, [A]).evaluate(X, panel(A), "unused", 60)
        dev = adapter(root, role, [B])
        # Stub only market-panel I/O and spec loader. Keep real group computation,
        # task parquet joins, scoring, action selection and benchmark aggregation.
        proto = NS(compute=lambda df: df["signal"])
        with patch.object(ab, "load_panel", return_value=panel(B)), \
                patch.object(ab, "load_prototype_spec", return_value=proto):
            report = ab.evaluate_admitted_pool(cfg, [B], [{"spec_path": "synthetic"}],
                    target_role=role, target_horizon_s=60, dev_evaluator=dev)
        current = dev.evaluate(X, panel(B), "unused", 60)
        headline = report["dev_eval"]["mean_dev_" + metric]
        if role == "maker_fill_pred":
            # Independent pairwise definition. Generated features have no ties.
            scores = X * train.train_metrics["sign"]
            frozen = (scores[dev_delta > 0, None] > scores[dev_delta < 0]).mean()
            extra = dict(train_sign=train.train_metrics["sign"], dev_sign=current.train_metrics["sign"])
            # On the same synthetic day, best-bid depletion is concentrated at
            # high values while actual sell-probe fills occur at low values.
            val = panel(B).with_columns(oir=X, bid1_qty=np.where((X>=50) & (X%2==0), 300, 100),
                                        ask1_qty=pl.lit(100), fwd_mid_ret_60s=X/1e5)
            cache = orch.PanelCache(val, ["oir"], [], 60)
            metrics, consistent, _ = engine._role_validation(
                orch.parse_expression("oir"), cache, val, adapter(root, role, [A]),
                role, dict(qual_score=train.qual_score, **train.train_metrics))
            extra.update(inner_val_proxy=metrics["proxy"], proxy_raw_auc=metrics["raw_auc"],
                         proxy_sign_consistent=bool(consistent))
        else:
            # Feature values and their order are identical on both days, so applying
            # the training action to day B is exact for this controlled reversal.
            frozen = dev_delta[train.trigger_mask].mean()
            extra = dict(train_indices=np.flatnonzero(train.trigger_mask).tolist(),
                         dev_indices=np.flatnonzero(current.trigger_mask).tolist())
        output[role] = dict(metric=metric, benchmark=headline, frozen=float(frozen), **extra)
    return output


def random_control(root):
    # No signal, 50/50 classes, zero-mean task deltas. Independent feature
    # permutations across splits. Both score paths use exactly the same labels.
    rng = np.random.default_rng(42)
    scores = []
    adapters = {role: [adapter(root, role, [d]) for d in (A, B)]
                for role in ("maker_fill_pred", "maker_filter")}
    panels = [panel(d) for d in (A, B)]
    for _ in range(256):
        xs = [rng.permutation(X) for _ in panels]
        def pair(role):
            return [ev.evaluate(x, df, "unused", 60)
                    for ev, x, df in zip(adapters[role], xs, panels)]
        fit, dev = pair("maker_fill_pred")
        values = xs[1] * fit.train_metrics["sign"]
        frozen_auc = (values[:50, None] > values[50:]).mean()
        tr, dv = pair("maker_filter")
        frozen_mask = tr.trigger_mask[np.argsort(xs[0])][xs[1].astype(int)]
        scores.append([dev.train_metrics["auc"], frozen_auc, dv.train_metrics["delta_bp"],
                       ((49.5-X[frozen_mask])/10).mean()])
    return dict(permutations=len(scores), seed=42, **dict(zip(
        ("dev_auc", "frozen_auc", "dev_selected_delta_bp", "frozen_selected_delta_bp"),
        np.mean(scores, axis=0).tolist())))


def safeguards(root, cfg):
    lock = root/"explore/holdout_locks.jsonl"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text("", encoding="utf8")
    role = "maker_fill_pred"
    cached = adapter(root, role, [A], holdout_lock_paths=[lock])
    cached.evaluate(X, panel(A), "unused", 60)
    lock.write_text(json.dumps({"holdout_dates": [A]})+"\n", encoding="utf8")
    result = {}
    for name, fn in (
        ("benchmark", lambda: ab._check_dates(cfg, [A], (), ())),
        ("new_adapter_explicit_lock", lambda: adapter(root, role, [A], holdout_lock_paths=[lock])),
        ("cached_adapter_after_lock", lambda: cached.evaluate(X, panel(A), "unused", 60)),
    ):
        try:
            fn()
            result[name] = "accepted"
        except ValueError as exc:
            result[name] = "blocked: " + str(exc)
    campaign = orch.CampaignConfig(holdout_days=0, memory_path=root/"memory.json",
                                   emit_dir=root/"specs", auto_screen=True)

    class SchemaBoundary(Exception):
        pass

    # Stop at the first request for schema, before reading any real input.
    with patch.object(orch, "discover_available_columns", side_effect=SchemaBoundary) as read:
        try:
            orch.run_campaign(cfg, DAYS, campaign, None)
        except SchemaBoundary:
            result["campaign_requested_fake_locked_schema"] = read.call_args.args[1] == A
        except ValueError as exc:
            result["campaign"] = str(exc)

    campaign.emit_dir.mkdir()
    brief = orch.SearchBrief("r", "flow", ["oir", "wdi"], target_horizon_s=60)
    fake = NS(report={"champions": [dict(expression="oir", validation={"mean_ic": 1.})]},
              champions=[orch.parse_expression("oir")])
    review = {"decisions": [dict(index=0, decision="admit", name="audit", mechanism="flow persistence",
                                inspiration="synthetic", simplified_expression="wdi")]}
    failure = dict(screen_passed=False, causality_ok=False, screen_status="rejected", oos_ic=None)
    with patch.object(orch, "_screen", return_value=failure):
        admitted, vetoed, protos = orch._distill(cfg, DAYS, campaign, brief,
                                                "typed_gp", fake, review, set())
    result["failed_screen"] = dict(admitted=len(admitted), vetoed=len(vetoed), reusable=len(protos))
    campaign.auto_screen = False
    items, _, protos = orch._distill(cfg, DAYS, campaign, brief, "typed_gp", fake, review, set())
    if items:
        item = items[0]
        frame = panel(B).with_columns(oir=X, wdi=-X)
        values = orch._eval_proto_on_panel(protos[item["name"]], frame)
        result["simplification"] = dict(validated=item["validated_expression"], emitted=item["expression"],
                                         stored_ic=item["val_ic"], emitted_corr=float(np.corrcoef(values, X)[0, 1]))
    # A completely unrelated old partition. An existence-only cache will skip.
    path = panel_path(cfg, "same_name", B)
    path.parent.mkdir(parents=True)
    pl.DataFrame({"old": [1]}).write_parquet(path)
    with patch.object(runner, "load_panel", side_effect=AssertionError("unexpected input read")):
        result["different_schema_cache"] = runner.run_prototype(cfg, NS(name="same_name"), [B]).status
    fixture(root, DAYS[2], duplicate=True)
    two = pl.concat([panel(d) for d in DAYS[2:4]])
    partial = adapter(root, role, DAYS[2:4])
    try:
        partial.evaluate(two["signal"].to_numpy(), two, "unused", 60)
        grid = partial._grid
        result["partial_duplicate"] = dict(expected_days=2, scored_days=grid["date"].n_unique(),
                                           rows=grid.height, unique_tasks=grid["task_id"].n_unique())
    except ValueError as exc:
        result["partial_duplicate"] = str(exc)
    return result


def archived_specs():
    """Compare the shipped programs with their search trees, without using any market panels."""
    source = ROOT/"output/alphaprobe_phase3_ab"
    summary = {}
    for scenario in ("predictive_3s_sz5_60s", "maker_fill_pred_l3_taskbench", "maker_filter_l3_taskbench"):
        folder = source/scenario
        ab_result = json.loads((folder/"ab_results.json").read_text(encoding="utf8"))
        role = ab_result["target_role"]
        report = dict(arms={}, distinct_expressions=0, screen_unset=0, nonportable_paths=0,
                      checked=0, discrepancies=[], prefix_failures=[])
        expressions = set()
        for arm in ("flat", "dag_softmax", "dag_top1_cross_pair"):
            path = folder/arm
            memory = json.loads((path/"memory.json").read_text(encoding="utf8"))
            warm = [r["expression"] for r in memory["admitted_factors"] if not r.get("spec_path")]
            new = [r for r in memory["admitted_factors"] if r.get("spec_path")]
            actual = ab_result["arms"][arm]
            if len(new) != actual["new_admitted_count"] or warm != ab_result["initial_admitted"]:
                raise ValueError("archive count or warm-start mismatch")
            report["arms"][arm] = len(new)
            for item in new:
                name = item["name"]
                old = PureWindowsPath(item["spec_path"])
                report["nonportable_paths"] += int(old.is_absolute())
                report["screen_unset"] += int(item.get("screen_passed") is None)
                if old.name != name+".py" or not name.isidentifier():
                    raise ValueError(name)
                proto = orch.load_prototype_spec(path/"specs"/old.name)
                if proto.name != name:
                    raise ValueError(name)
                expr = item["expression"]
                expressions.add(expr)
                tree = orch.parse_expression(expr, target_type=orch.allowed_root_types_for_role(role))
                rng = np.random.default_rng(42)
                n = 512
                columns = {k:rng.uniform(1, 10, n) for k in sorted(tree.columns)}
                for case in ("continuous", "ties_gaps"):
                    if case == "ties_gaps":
                        for x in columns.values():
                            x[:] = np.rint(x)
                            x[::47] = np.nan
                    frame = pl.DataFrame(dict(date=[A]*n, instrument=["159915.SZ"]*n,
                                              ts_ms=np.arange(n)*3000, fwd_mid_ret_60s=0., **columns))
                    expected = orch.PanelCache(frame, tree.columns, [], 60).evaluate(tree)
                    emitted = orch._eval_proto_on_panel(proto, frame)
                    prefix = orch._eval_proto_on_panel(proto, frame.head(317))
                    mismatch = ~np.isclose(expected, emitted, equal_nan=True, atol=1e-10, rtol=1e-7)
                    if mismatch.any():
                        report["discrepancies"].append(dict(arm=arm, case=case, formula=expr,
                                                             rows=int(mismatch.sum())))
                    if not np.allclose(emitted[:317], prefix, equal_nan=True, atol=1e-10, rtol=1e-7):
                        report["prefix_failures"].append([arm, name, case])
                report["checked"] += 1
        report["distinct_expressions"] = len(expressions)
        if role == "maker_filter" and list(report["arms"].values()) == [0, 0, 1]:
            arms = ab_result["arms"]
            n = len(ab_result["initial_admitted"])
            report["single_new_inferred"] = {
                k: (n+1)*v-n*arms["flat"]["dev_eval"][k]
                for k,v in arms["dag_top1_cross_pair"]["dev_eval"].items() if k.startswith("mean_dev_")}
        summary[role] = report
    return summary


def reports():
    from arbbench.protocol import DAYS as legacy_days, record
    folder = ROOT/"backtest_review/phase_1217"
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    days = [d for block in manifest["plan"]["blocks"] for d in block]
    if len(set(days)) != 22 or any(d[:6] not in ("202607", "202608") for d in days):
        raise ValueError("expected admitted training blocks")
    record("mining_review", "panel", days, source=manifest["run"], kind="summary_only")

    def data(name):
        path = folder/name
        if sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(name)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if {r["day"] for r in rows} - set(days):
            raise ValueError("unplanned day")
        return rows

    rounds, tasks = data("rounds.csv"), data("stock_tasks.csv")
    record("mining_review", "legacy", legacy_days, kind="archived_metadata_only")
    path = ROOT/"outputs/factor-audit/pool.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(set(r["factor_id"] for r in rows)) != len(rows) or any(r["status"] != "historical_only" for r in rows):
        raise ValueError("expected unique historical registry")
    pool = [r for r in rows if r["reference"] == "false"]
    watch = [r for r in pool if r["quality_watch"] == "true"]
    reps = [r for r in watch if r["keep"] == "true"]
    dependencies = Counter(col for row in reps for col in set(row["dependencies"].split(",")))
    dynamic = [r for r in tasks if r["arm"] == "dynamic"]
    slow = Counter(r["day"] for r in dynamic if int(r["within_5s"]) < int(r["qty"]))
    return dict(archive=archived_specs(), registry=dict(sha256=sha256(path.read_bytes()).hexdigest(), count=len(rows),
                origin=Counter(r["origin"] for r in rows), candidates=len(pool), watch=len(watch),
                representatives=Counter(r["cohort"] for r in reps), input_counts=dependencies,
                positive_legacy_scores={key: sum(float(r[key] or 0)>0 for r in pool)
                                        for key in ("maker", "maker_gain", "taker")}),
                phase=dict(run=manifest["run"], rows=len(rounds), days=len(days),
                unique_day_time_direction=len({(r["day"], r["start_ts"], r["direction"]) for r in rounds}),
                base=Counter(r["direction"] for r in rounds if r["arm"]=="base"),
                dynamic_tasks=len(dynamic), unfinished_at_5s=sum(slow.values()), slow_by_day=slow,
                same_entry_both_arms=len({(r["day"],r["entry"]) for r in dynamic} &
                                         {(r["day"],r["entry"]) for r in tasks if r["arm"]=="sized"})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = NS(out_root=root, reports_dir=root/"reports")
        output = dict(synthetic_reversal=reversal(root, cfg), synthetic_null=random_control(root),
                      synthetic_checks=safeguards(root, cfg))
    if args.reports:
        output.update(reports())
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
