"""Development-only benchmark checks on synthetic three-second panels and FIFO probes."""
import json
from pathlib import Path
import re

import numpy as np
import pytest

from hft_autofactor.explore.gp import dag_ab_benchmark as ab
from hft_autofactor.explore.gp.ast_node import allowed_root_types_for_role, canonical_key, parse_expression
from hft_autofactor.explore.gp.dag_retriever import RoleEvalResult
from hft_autofactor.explore.gp.engine import SearchBrief
from hft_autofactor.explore.gp.fitness import split_gp_dates
from hft_autofactor.explore.gp.memory import ResearchMemory
from hft_autofactor.explore.gp.orchestrator import build_distill_prompt, build_plan_prompt, build_relay_prompt
from hft_autofactor.explore.gp.types import COLUMN_TYPES, ColType
from test_dag_phase2 import adapter, snapshots, write_probes
from test_explore_gp import make_day


DAYS = [f"202603{i:02d}" for i in range(1, 13)]
SPLIT = split_gp_dates(DAYS)
ARMS = ["flat", "dag_softmax", "dag_top1_cross_pair"]
WARM = [dict(name=c, expression=c) for c in ("oir", "wdi")]
OPTIONS = dict(target_horizon_s=60, holdout_days=0, seed=13, population_size=12, generations=2,
               rounds=2, relay_epochs=2)


def _check_seeds(response, role, columns):
    types = {c: COLUMN_TYPES[c] for c in columns}
    nodes = [parse_expression(e, types, target_type=allowed_root_types_for_role(role))
             for e in response["seed_expressions"]]
    assert 2 <= len(nodes) <= 3 and len(set(map(canonical_key, nodes))) == len(nodes)
    return nodes


@pytest.mark.parametrize("role,partner", [("predictive", "ofi_15s"), ("maker_filter", "rv_60s")])
def test_typed_plans_pair_tombstones_and_relay(role, partner):
    columns = ["wdi", "oir", partner, "mid_px"]
    memory = dict(underexplored_columns=["wdi", "mid_px"], admitted_factors=WARM)
    lineage = dict(selected_parents=[dict(expression="ts_mean(oir, 5)", failed_siblings=[])],
                   suggested_cross_partner=dict(expression=partner), sampling_strategy="top1_cross_pair")
    llm = ab.DeterministicCampaignLLM(seed=4)

    def plan(context):
        prompt = build_plan_prompt(memory, columns, {}, ["typed_gp"], "camp_1", 60, 3, context, role)
        response = llm.complete_json("", prompt, tag="camp_1_plan")
        assert response["backend"] == "typed_gp" and len(response["allowed_columns"]) == 3
        _check_seeds(response, role, response["allowed_columns"])
        return response

    first = plan(lineage)
    assert first == plan(lineage)
    assert set(first["allowed_columns"]) == {"oir", partner, "wdi"}
    cross = first["seed_expressions"][0]
    assert "ts_mean(oir, 5)" in cross and partner in cross
    dead = cross.replace(" ", "")
    if role == "predictive":
        dead = "add_z(ofi_15s,ts_mean(oir,5),20)"
        assert canonical_key(parse_expression(dead)) == canonical_key(parse_expression(cross))
    lineage["suggested_cross_partner"]["failed_siblings"] = [dict(expression=dead)]
    second = plan(lineage)
    assert cross not in second["seed_expressions"]
    assert any("ts_mean(oir, 5)" in e and partner in e for e in second["seed_expressions"])
    del lineage["suggested_cross_partner"]
    lineage["selected_parents"][0]["failed_siblings"] = [dict(expression="ts_mean(ts_mean(oir, 5), 20)")]
    single = plan(lineage)
    assert "ts_mean(ts_mean(oir, 5), 20)" not in single["seed_expressions"]
    assert any("ts_mean(oir, 5)" in e for e in single["seed_expressions"])
    flat = plan(None)
    assert "wdi" in flat["allowed_columns"] and any("wdi" in e for e in flat["seed_expressions"])

    brief = SearchBrief("camp_1", "flow", ["oir", "wdi", "rv_60s"], 60, target_role=role)
    summary = dict(epoch=1, failed_tombstones=["oir", "ts_delta(oir,20)"])
    prompt = build_relay_prompt(brief, summary, {}, failed_tombstones=["wdi"])
    response = llm.complete_json("", prompt, tag="camp_1_relay_1")
    nodes = _check_seeds(response, role, brief.allowed_columns)
    assert not {"oir", "wdi", "ts_delta(oir, 20)"}.intersection(response["seed_expressions"])
    assert any(n.out_type == ColType.MAG for n in nodes) == (role == "maker_filter")


@pytest.mark.parametrize("role", ["predictive", "maker_filter"])
def test_train_only_review_validity_duplicates_and_cap(role):
    brief = SearchBrief("camp_1", "flow", ["oir", "wdi", "rv_60s"], target_role=role)
    rows = [dict(expression=e, train=metrics, validation=dict(qual_score=-999.))
            for e, metrics in [("oir", dict(qual_score=2)), ("fake(oir)", dict(icir=1)),
                               ("wdi", dict(qual_score=0., icir=10.)), ("rv_60s", dict(qual_score=3.)),
                               ("wdi", dict(icir=-1.)), ("wdi", dict(icir=-1.)),
                               ("ts_mean(oir, 5)", dict(qual_score=.1)), ("tanh_clip(oir)", dict(icir=2))]]
    expected = [3, 4] if role == "maker_filter" else [4, 6]
    for lineage in (None, dict(selected_parents=[])):
        llm = ab.DeterministicCampaignLLM(initial_admitted=WARM[:1])
        prompt = build_distill_prompt(brief, "typed_gp", rows, lineage, role)
        decisions = llm.complete_json("", prompt, tag="camp_1_distill")["decisions"]
        assert [d["index"] for d in decisions] == list(range(len(rows)))
        assert [d["index"] for d in decisions if d["decision"] == "admit"] == expected
        for i in expected:
            item = decisions[i]
            assert re.fullmatch("[a-z][a-z0-9_]*", item["name"])
            assert rows[i]["expression"] in item["mechanism"]
            assert item["expr_matches_mechanism"] and item["simplified_expression"] is None
        for i in (0, 1, 2, 5):
            assert decisions[i]["veto_reason"] == "redundant_or_weak_train"
        assert decisions[-1]["veto_reason"] == "admit_cap"
        again = llm.complete_json("", prompt, tag="camp_2_distill")["decisions"]
        assert all(again[i]["veto_reason"] == "redundant_or_weak_train" for i in expected)


def test_action_overlap():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([0, 1, 1, 0], bool)
    for masks in ({}, {"a": a}):
        assert ab.compute_action_overlap_metrics(masks) == dict(
            n_masked=len(masks), mean_action_jaccard=0., max_action_jaccard=0.)
    for other, expected in [(a, 1.), (~a, 0.), (b, 1 / 3)]:
        assert ab.compute_action_overlap_metrics(dict(a=a, b=other)) == dict(
            n_masked=2, mean_action_jaccard=expected, max_action_jaccard=expected)
    result = ab.compute_action_overlap_metrics(dict(a=a, b=b, c=~a))
    assert result["mean_action_jaccard"] == pytest.approx(2 / 9)
    assert result["max_action_jaccard"] == 1 / 3
    with pytest.raises(ValueError, match="aligned"):
        ab.compute_action_overlap_metrics(dict(a=a, b=b[:1]))


def test_cold_start_equal_plans_and_restricted_relay():
    cols = ["oir", "wdi", "rv_60s", "depth_bid5"]
    llm = ab.DeterministicCampaignLLM(seed=7)
    plans = []
    for context in (None, dict(selected_parents=[], sampling_strategy="softmax")):
        prompt = build_plan_prompt(dict(underexplored_columns=cols), cols, {}, ["typed_gp"], "camp_1", 60, 3,
                                   lineage_context=context)
        plans.append(llm.complete_json("", prompt, tag="camp_1_plan"))
    assert plans[0] == plans[1]
    brief = SearchBrief("camp_1", "flow", cols, 60, allowed_ops=["pos_part"], target_role="maker_filter")
    prompt = build_relay_prompt(brief, dict(epoch=1), {}, failed_tombstones=cols)
    response = llm.complete_json("", prompt, tag="camp_1_relay_1")
    assert set(response["seed_expressions"]) == {"pos_part(oir)", "pos_part(wdi)"}


def test_guard_before_search_or_evaluation(small_cfg, tmp_path, monkeypatch):
    lock = tmp_path / "locks.jsonl"
    lock.write_text('{"holdout_dates":["20260101"]}\n\n{"holdout_dates":["20260312"]}\n')
    monkeypatch.setattr(ab, "load_panel", lambda *a: pytest.fail("read locked panel"))
    monkeypatch.setattr(ab, "run_campaign", lambda *a, **kw: pytest.fail("started search"))
    for opts in [dict(holdout_lock_paths=[lock]), dict(forbidden_dates=[DAYS[-1]])]:
        with pytest.raises(ValueError, match="holdout"):
            ab.evaluate_admitted_pool(small_cfg, DAYS[-2:], WARM, target_role="predictive",
                                      target_horizon_s=60, **opts)
        with pytest.raises(ValueError, match="holdout"):
            ab.run_ab_comparison(small_cfg, DAYS, tmp_path / "blocked", **opts)
    assert not (tmp_path / "blocked").exists()
    default = small_cfg.out_root / "explore" / "holdout_locks.jsonl"
    default.parent.mkdir(exist_ok=True)
    default.write_text('{"holdout_dates":["20260301"]}\n')
    with pytest.raises(ValueError, match="holdout"):
        ab.run_ab_comparison(small_cfg, DAYS, tmp_path / "blocked")
    lock.write_text("{}\n")
    with pytest.raises(ValueError, match="invalid holdout_dates"):
        ab.evaluate_admitted_pool(small_cfg, DAYS[-1:], [], target_role="maker_filter",
                                  target_horizon_s=60, holdout_lock_paths=[lock])


@pytest.fixture
def panel_cfg(small_cfg):
    for i, day in enumerate(DAYS):
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        make_day(day, 100 + i).reverse().write_parquet(path)
    return small_cfg


def test_pool_alignment_health_and_headlines(panel_cfg):
    opts = dict(target_role="maker_filter", target_horizon_s=60)
    empty = ab.evaluate_admitted_pool(panel_cfg, DAYS[-2:], [], **opts)
    assert empty["pool_health"]["effective_rank"] == 0 and empty["dev_eval"]["mean_dev_qual"] is None
    calls = []

    class Evaluator:
        def evaluate(self, values, panel, label, horizon):
            assert panel.equals(panel.sort("date", "instrument", "ts_ms"))
            assert label == "fwd_mid_ret_60s" and horizon == 60
            col = WARM[len(calls)]["expression"]
            expected = panel[col].to_numpy()
            np.testing.assert_allclose(values, np.where(np.isfinite(expected), expected, np.nan))
            calls.append(col)
            q = len(calls)
            return RoleEvalResult("maker_filter", q, dict(quality_gain_bps=q, delta_bp=2*q),
                                  "action_jaccard", trigger_mask=np.arange(len(values)) < q)

    result = ab.evaluate_admitted_pool(panel_cfg, DAYS[-2:][::-1], WARM, dev_evaluator=Evaluator(), **opts)
    assert result["dev_eval"] == dict(mean_dev_qual=1.5, median_dev_qual=1.5, best_dev_qual=2.,
                                      mean_dev_quality_gain_bps=1.5, mean_dev_delta_bp=3.)
    assert result["action_overlap"] == dict(n_masked=2, mean_action_jaccard=.5, max_action_jaccard=.5)
    assert 1 < result["pool_health"]["effective_rank"] <= 2
    assert result["pool_health"]["mean_abs_corr"] == result["pool_health"]["max_abs_corr"]
    duplicate = ab.evaluate_admitted_pool(panel_cfg, DAYS[-2:], WARM[:1] * 2, **opts)
    assert duplicate["pool_health"]["effective_rank"] == pytest.approx(1.)
    assert duplicate["pool_health"]["max_abs_corr"] == pytest.approx(1.)


def _entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_duplicate_rate_and_skips(tmp_path):
    config = ab.CampaignConfig(rounds=2, population_size=10, generations=1)
    memory = ResearchMemory(total_effective_trials=8., total_raw_evals=20)
    rounds = []
    for i, formulas in enumerate([["oir", "add_z(oir, wdi, 5)"], ["add_z(wdi, oir, 5)", "wdi"]], 1):
        gp = dict(population_size=10, generations=1, seed=config.seed + i)
        search = dict(brief=dict(gp_config=gp), generations=[{}], gp_raw_evals=10,
                      champions=[dict(expression=e) for e in formulas], tombstone_skips=["oir"] * i)
        rounds.append(dict(backend="typed_gp", search_report=search))
    summary = ab._search_summary(config, dict(rounds=rounds), memory, ab.TrialLedger(tmp_path / "trials.jsonl"), 0)
    assert summary["cross_round_duplicate_rate"] == .25
    assert summary["tombstone_skips"] == 3


def test_empty_pool_and_excluded_tail(panel_cfg, tmp_path):
    # No parquet files exist for the trailing dates. Search and evaluation must both exclude them.
    tail = ["20260313", "20260314"]
    report = ab.run_ab_comparison(panel_cfg, DAYS + tail, tmp_path / "cold", holdout_days=2,
                                  forbidden_dates=tail, rounds=1, population_size=6, generations=1,
                                  max_admit_per_round=0)
    assert report["dev_test"] == list(SPLIT.dev_test)
    for arm in report["arms"].values():
        assert arm["n_admitted"] == arm["new_admitted_count"] == 0
        assert arm["yield_per_100_eff_trials"] == 0 and arm["dev_eval"]["mean_dev_qual"] is None
        assert arm["relative_trial_ratio"] == 1.


def test_reject_changed_budget_before_dev(panel_cfg, tmp_path, monkeypatch):
    run = ab.run_campaign

    def altered(*args, **kwargs):
        result = run(*args, **kwargs)
        result["rounds"][0]["search_report"]["brief"]["gp_config"]["population_size"] += 1
        return result

    monkeypatch.setattr(ab, "run_campaign", altered)
    monkeypatch.setattr(ab, "evaluate_admitted_pool", lambda *a, **kw: pytest.fail("opened dev_test"))
    with pytest.raises(ValueError, match="unequal GP search budget"):
        ab.run_ab_comparison(panel_cfg, DAYS, tmp_path / "unequal", **OPTIONS)
    assert not (tmp_path / "unequal" / "ab_results.json").exists()


def test_equal_budget_isolation_and_determinism(panel_cfg, tmp_path):
    root = tmp_path / "first"
    report = ab.run_ab_comparison(panel_cfg, DAYS, root, initial_admitted=WARM, **OPTIONS)
    assert report == json.loads((root / "ab_results.json").read_text(encoding="utf-8"))
    json.dumps(report, allow_nan=False)
    assert report["equal_budget"] and not report["holdout_touched"]
    assert report["dev_test"] == list(SPLIT.dev_test)
    assert list(report["arms"]) == ARMS
    markdown = (root / "AB_REPORT.md").read_text(encoding="utf-8")
    assert markdown == ab.format_ab_report_markdown(report)
    for phrase in [*ARMS, "Holdout was NOT touched", "Effective trials", "Mean dev IC", "Mean dev ICIR",
                   *SPLIT.dev_test]:
        assert phrase in markdown
    for name, arm in report["arms"].items():
        folder = root / name
        memory = ResearchMemory.load(folder / "memory.json")
        assert [r["expression"] for r in memory.admitted_factors[:2]] == ["oir", "wdi"]
        assert arm["n_admitted"] == len(memory.admitted_factors)
        assert 0 < arm["new_admitted_count"] == arm["n_admitted"] - 2 <= 4
        for item in memory.admitted_factors[2:]:
            assert Path(item["spec_path"]).parent == folder / "specs"
            assert item["expression"] == item["validated_expression"]
        assert arm["raw_evals"] == 48 and arm["rounds"] == 2 and arm["seed"] == 13
        assert arm["effective_trials"] == sum(r["effective_trials"] for r in memory.rounds)
        assert arm["yield_per_100_eff_trials"] == 100 * arm["new_admitted_count"] / arm["effective_trials"]
        assert arm["relative_trial_ratio"] == arm["effective_trials"] / report["arms"]["flat"]["effective_trials"]
        assert 0 <= arm["cross_round_duplicate_rate"] <= 1
        assert arm["dev_eval"].keys() >= {"mean_dev_qual", "mean_dev_ic", "mean_dev_icir"}
        entries = _entries(folder / "trial_ledger.jsonl")
        assert len(entries) == 4 and arm["ledger_total_weight"] == sum(e["n_trials_weight"] for e in entries)
        assert [e["params"]["seed"] for e in entries[::2]] == [14, 15]
        audit = _entries(folder / "dev_test_audit.jsonl")
        assert [r["val_dates"] for r in audit] == [list(SPLIT.inner_val)] * 2 + [list(SPLIT.dev_test)]
        assert audit[-1]["identifier"] == name and audit[-1]["n_candidates_evaluated"] == arm["n_admitted"]
        if name == "flat":
            assert not memory.dag and arm["dag_edges_count"] == arm["dag_max_depth"] == 0
        else:
            assert memory.rounds[0]["parent_ids"]
            assert arm["dag_edges_count"] == len(memory.get_dag().edges) > 0 and arm["dag_max_depth"] > 0
    assert not (panel_cfg.reports_dir / "trial_ledger.jsonl").exists()
    assert not (panel_cfg.out_root / "explore" / "dev_test_audit.jsonl").exists()
    with pytest.raises(FileExistsError):
        ab.run_ab_comparison(panel_cfg, DAYS, root, initial_admitted=WARM, **OPTIONS)
    assert report == ab.run_ab_comparison(panel_cfg, DAYS[::-1], tmp_path / "repeat", initial_admitted=WARM,
                                          **OPTIONS)


def test_maker_filter_with_separate_fifo_probes(small_cfg, tmp_path, monkeypatch):
    root = tmp_path / "maker"
    for i, day in enumerate(DAYS):
        part = snapshots(day)
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        part.write_parquet(path)
        if day in SPLIT.inner_train or day in SPLIT.dev_test:
            write_probes(tmp_path, part, "microbench", i)
    role = "maker_filter"
    train = adapter(tmp_path, role, days=SPLIT.inner_train)
    dev = adapter(tmp_path, role, days=SPLIT.dev_test)
    calls = []
    evaluate = dev.evaluate

    def after_search(values, panel, label, horizon):
        assert all(len(_entries(root / name / "trial_ledger.jsonl")) == 4 for name in ARMS)
        assert set(panel["date"]) == set(SPLIT.dev_test)
        calls.append(1)
        return evaluate(values, panel, label, horizon)

    monkeypatch.setattr(dev, "evaluate", after_search)
    initial = [*WARM, dict(name="risk", expression="rv_60s")]
    report = ab.run_ab_comparison(small_cfg, DAYS, root, target_role=role, initial_admitted=initial,
                                  train_role_evaluator=train, dev_evaluator=dev, **OPTIONS)
    assert len(calls) == sum(a["n_admitted"] for a in report["arms"].values())
    for name, arm in report["arms"].items():
        assert arm["target_role"] == role and arm["raw_evals"] == 48
        assert arm["action_overlap"]["n_masked"] == arm["n_admitted"] >= 3
        assert arm["dev_eval"]["best_dev_qual"] == pytest.approx(45.)
        assert arm["dev_eval"]["mean_dev_quality_gain_bps"] > 0
        assert "mean_dev_delta_bp" in arm["dev_eval"]
        if name != "flat":
            memory = ResearchMemory.load(root / name / "memory.json")
            assert set(memory.rounds[0]["retrieval_posterior"]) == {"risk", "oir", "wdi"}
            assert len(memory.rounds[0]["parent_ids"]) == (2 if name == "dag_top1_cross_pair" else 1)
