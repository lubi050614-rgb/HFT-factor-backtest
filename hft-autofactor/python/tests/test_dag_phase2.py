"""Synthetic FIFO probes and end-to-end role-conditioned DAG searches."""
import json

import numpy as np
import polars as pl
import pytest

from hft_autofactor.explore.gp import engine, orchestrator as orch, pysr_search
from hft_autofactor.explore.gp.ast_node import (
    allowed_root_types_for_role, crossover_trees, mutate_tree, parse_expression, random_tree, to_expr_str)
from hft_autofactor.explore.gp.dag_retriever import (
    ExternalProbeAdapter, FactorDAG, FactorNode, HFTBayesianRetriever, RoleEvalResult)
from hft_autofactor.explore.gp.engine import GPConfig, GPResult, SearchBrief, run_gp_search
from hft_autofactor.explore.gp.fitness import split_gp_dates
from hft_autofactor.explore.gp.memory import ResearchMemory
from hft_autofactor.explore.gp.pysr_macros import build_macro_synthesis_prompt, diagnose_parent_weaknesses
from hft_autofactor.explore.gp.types import COLUMN_TYPES, ColType


def test_multi_root_variation_and_directional_rng():
    rng = np.random.default_rng(123)
    cols = ["oir", "wdi", "rv_60s"]
    ops = ["ts_mean", "tanh_clip", "ts_delta", "gate_high"]
    # Recorded from the original single-type generator, including the next draw.
    assert [to_expr_str(random_tree(rng, ColType.DIR, cols, ops)) for _ in range(6)] == [
        "oir", "ts_delta(rv_60s, 40)", "gate_high(wdi, rv_60s, 10)", "ts_delta(rv_60s, 100)",
        "gate_high(ts_delta(rv_60s, 100), rv_60s, 20)", "tanh_clip(ts_mean(gate_high(oir, rv_60s, 10), 10))"]
    assert rng.integers(100000) == 86612
    roots = allowed_root_types_for_role("maker_filter")
    trees = [random_tree(rng, roots, cols + ["mid_px"], ops) for _ in range(50)]
    assert {n.out_type for n in trees} == roots
    mag = parse_expression("rv_60s", target_type=roots)
    directional = parse_expression("oir")
    assert random_tree(rng, roots, ["rv_60s"], []) == mag
    assert crossover_trees(rng, directional, mag, target_type=roots) == mag
    assert mutate_tree(rng, mag, ["depth_bid5"], [], target_type=roots).col == "depth_bid5"
    px = parse_expression("mid_px", target_type=ColType.PX)
    with pytest.raises(ValueError):
        mutate_tree(rng, px, cols, target_type=roots)
    with pytest.raises(ValueError):
        crossover_trees(rng, mag, px, target_type=roots)
    with pytest.raises(ValueError):
        random_tree(rng, roots, ["mid_px"], [])


DAYS = ["20260101", "20260102"]
ROLES = ["taker", "maker_filter", "maker_fill_pred", "maker_toxicity", "arb_risk"]


def snapshots(day, n=100):
    i = np.arange(n)
    x = np.where(i % 2 == 0, i + 1., -i)
    return pl.DataFrame(dict(date=day, instrument="159915.SZ", ts_ms=i * 3000,
                             oir=x, wdi=np.sin(i), rv_60s=x + n, spread_bps=2., flags=0,
                             depth_bid5=np.where(x > 0, 10., 1.), depth_ask5=10.,
                             fwd_mid_ret_60s=x / 1e4))


def write_probes(root, panel, source, day_no=0):
    day = panel["date"][0]
    x = panel["oir"].to_numpy()
    ts = panel["ts_ms"].to_numpy()
    n = len(x)
    if source == "microbench":
        side = np.tile([-1, 1], n)
        x = np.repeat(x, 2)
        edge = (1 + day_no) * x
        valid = pl.DataFrame(dict(ts_ms=np.repeat(ts, 2), side=side, delay_ms=10, size=100,
            entry_px=100., entry_qty=50, limit_px=100., filled=np.where(x > 0, 100, 0),
            tk_exit60=100 + edge / 100, mk_exit60=100 + side * x / 100,
            move5=-np.abs(x), move30=-2 * np.abs(x)))
        wrong = valid.with_columns(delay_ms=20, filled=0)
        pl.concat([valid, wrong], how="vertical_relaxed").reverse().write_parquet(root / f"{day}_159915.parquet")
    else:
        folder = root / day / "159915"
        folder.mkdir(parents=True)
        ids = np.arange(n)
        pl.DataFrame(dict(task_id=ids, ts_ms=ts, l3_spread_ticks=1, l3_imb=.1)).reverse().write_parquet(
            folder / "features.parquet")
        valid = pl.DataFrame(dict(task_id=ids, entry_ms=50, ttl_s=30, target_qty=100, arrival_valid=True,
            gtx_cross=False, maker_qty=np.where(x > 0, 100, 0), delta_bp=(day_no + 1) * x,
            passive_vs_wait_bp=x, base_left=0, policy_left=np.where(x > 95, 1, 0),
            marked=x < -95, move5=-np.abs(x), move30=-2 * np.abs(x)))
        variants = [valid.with_columns(pl.lit(999).alias(k), maker_qty=0)
                    for k in ("entry_ms", "ttl_s", "target_qty")]
        pl.concat([valid, *variants], how="vertical_relaxed").write_parquet(folder / "pairs.parquet")


def adapter(root, role, source="microbench", days=DAYS, **kwargs):
    return ExternalProbeAdapter(root, role, source=source, allowed_train_dates=days, delay_ms=10,
                                entry_ms=50, ttl_s=30, target_qty=100, **kwargs)


@pytest.mark.parametrize("source", ["microbench", "taskbench"])
@pytest.mark.parametrize("role", ROLES)
def test_probe_scores_and_alignment(tmp_path, role, source):
    parts = [snapshots(d) for d in DAYS]
    for i, part in enumerate(parts):
        write_probes(tmp_path, part, source, i)
    panel = pl.concat(parts)
    x = panel["oir"].to_numpy()
    probe = adapter(tmp_path, role, source)
    result = probe.evaluate(x, panel, "fwd_mid_ret_60s", 60)
    m = result.train_metrics
    assert result.role == role and np.isfinite(result.qual_score)
    assert np.isfinite(list(m.values())).all()
    micro = source == "microbench"
    size = 400 if micro else 200
    if role == "maker_fill_pred":
        assert result.div_mode == "residual_corr" and result.trigger_mask is None
        assert m["auc"] == 1 and m["fill_rate"] == .5 and 0 < m["brier_skill"] < 1
        assert result.qual_score == .5
    else:
        assert result.div_mode == "action_jaccard" and result.trigger_mask.shape == (size,)
        assert result.trigger_mask.dtype == bool
    if role == "taker":
        assert m["net_edge_bps"] == pytest.approx(95 * .75 if micro else 90 * 1.5)
        assert m["coverage"] == pytest.approx(.1) and m["daily_positive_rate"] == 1
        assert result.qual_score == pytest.approx(3.)
        if micro:
            paid = adapter(tmp_path, role, fee_bps=1.).evaluate(-x, panel, "fwd_mid_ret_60s", 60)
            assert paid.train_metrics["net_edge_bps"] == pytest.approx(95 * .75 - 1)
            assert paid.train_metrics["sign"] == -1
    if role == "maker_filter":
        assert m["admission_rate"] == pytest.approx(.05)
        assert m["fill_rate"] == 1 and m["matched_filled_edge_bps"] == pytest.approx(50.)
        assert m["quality_gain_bps"] == pytest.approx(45.)
        assert result.qual_score == pytest.approx(45. if micro else 44.6)
    if role in ("maker_toxicity", "arb_risk"):
        assert m["alert_rate"] == pytest.approx(.1) and result.qual_score > 0
        if role == "maker_toxicity":
            assert result.trigger_mask.sum() == size // 20
            assert result.qual_score == pytest.approx(45.)
            assert probe.evaluate(x, panel, "unused", 900).qual_score == pytest.approx(90.)

    # Missing factor rows never shorten, shift or reorder the behavior grid.
    y = np.sin(x)
    y[5::11] = np.nan
    other = probe.evaluate(y, panel, "fwd_mid_ret_60s", 60)
    shuffled = panel.reverse().with_columns(instrument=pl.lit("159915.SH"))
    same = probe.evaluate(x[::-1], shuffled, "fwd_mid_ret_60s", 60)
    np.testing.assert_allclose(result.behavior_vector, same.behavior_vector)
    assert other.behavior_vector.shape == result.behavior_vector.shape == (size,)
    np.testing.assert_array_equal(result.trigger_mask, same.trigger_mask)
    dag = FactorDAG()
    vectors, masks = {}, {}
    for key, r in zip(("oir", "wdi"), (result, other)):
        node = dag.add_node(FactorNode.from_admitted(dict(name=key, expression=key)))
        node.role_scores[role] = r.score_dict()
        vectors[key] = r.behavior_vector
        if r.trigger_mask is not None:
            masks[key] = r.trigger_mask
    posterior = HFTBayesianRetriever().score_nodes(dag, role, behavior_vectors=vectors, trigger_masks=masks)[2]
    assert sum(posterior.values()) == pytest.approx(1.) and set(posterior) == set(vectors)


def test_probe_guards_precede_io_and_exact_join(tmp_path, monkeypatch):
    locks = tmp_path / "holdout_locks.jsonl"
    locks.write_text('{"holdout_dates":["20260103"]}\n\n{"holdout_dates":["20260102"]}\n')
    for options in [dict(days=[]), dict(forbidden_dates=DAYS), dict(holdout_lock_paths=[locks])]:
        with pytest.raises(ValueError, match="allowed_train_dates"):
            adapter(tmp_path, "taker", **options)
    probe = adapter(tmp_path, "maker_fill_pred", days=DAYS[:1], holdout_lock_paths=[locks])
    part = snapshots(DAYS[0], 5000)
    write_probes(tmp_path, part, "microbench")
    values = part["oir"].to_numpy()
    assert len(probe.evaluate(values, part, "unused", 60).behavior_vector) == 8192
    with pytest.raises(ValueError, match="min_probes"):
        probe.evaluate(np.full_like(values, np.nan), part, "unused", 60)
    with pytest.raises(ValueError, match="min_probes"):
        probe.evaluate(values, part.with_columns(pl.col("ts_ms") + 1), "unused", 60)
    monkeypatch.setattr(probe, "_read", lambda *args: pytest.fail("date guard bypassed"))
    for date in (DAYS[1], "20260103", "20260104"):
        mixed = pl.concat([part, snapshots(date)])
        with pytest.raises(ValueError, match="date"):
            probe.evaluate(mixed["oir"].to_numpy(), mixed, "unused", 60)


@pytest.mark.parametrize("source", ["microbench", "taskbench"])
def test_matching_controls_and_configuration(tmp_path, source):
    panel = snapshots(DAYS[0])
    write_probes(tmp_path, panel, source)
    x = panel["oir"].to_numpy()
    with pytest.raises(ValueError, match="specify"):
        ExternalProbeAdapter(tmp_path, "maker_filter", source=source, allowed_train_dates=DAYS).evaluate(
            x, panel, "unused", 60)
    # All high-tail fills receive a better edge solely because of their spread.
    # A baseline matched on spread must remove that apparent gain.
    if source == "microbench":
        path = tmp_path / f"{DAYS[0]}_159915.parquet"
        panel = panel.with_columns(spread_bps=pl.when(pl.col("oir") > 90).then(4.).otherwise(1.))
        df = pl.read_parquet(path)
        df.with_columns(mk_exit60=100 + pl.col("side") * pl.when(
            (pl.col("ts_ms") >= 90 * 3000) & (pl.col("filled") > 0)).then(.1).otherwise(0.)).write_parquet(path)
    else:
        folder = tmp_path / DAYS[0] / "159915"
        path = folder / "features.parquet"
        pl.read_parquet(path).with_columns(
            l3_spread_ticks=pl.when(pl.col("task_id") >= 90).then(4).otherwise(1)).write_parquet(path)
        path = folder / "pairs.parquet"
        pl.read_parquet(path).with_columns(
            passive_vs_wait_bp=pl.when(pl.col("task_id") >= 90).then(10.).otherwise(0.)).write_parquet(path)
    probe = adapter(tmp_path, "maker_filter", source)
    result = probe.evaluate(x, panel, "unused", 60)
    assert result.train_metrics["quality_gain_bps"] == pytest.approx(0., abs=1e-10)

@pytest.fixture
def search_data(small_cfg, tmp_path):
    dates = [f"202602{i:02d}" for i in range(1, 13)]
    split = split_gp_dates(dates)
    for day in (*split.inner_train, *split.inner_val):
        panel = snapshots(day)
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        panel.write_parquet(path)
        if day in split.inner_train:
            write_probes(tmp_path, panel, "microbench")
    return small_cfg, dates, split


def test_lineage_mutation_crossover_and_relay(search_data, monkeypatch):
    cfg, dates, _ = search_data
    role = "maker_filter"
    roots = allowed_root_types_for_role(role)
    seeds = [dict(parent_id="A", expression="oir"), dict(parent_id="B", expression="wdi")]
    dead = "add_z(oir, wdi, 5)"
    brief = SearchBrief("phase2", "flow", ["oir", "wdi", "rv_60s"], 60,
        allowed_ops=["add_z", "pos_part", "tanh_clip", "sub_mag"], seed_expressions=[dead, "mid_px"],
        gp_config=GPConfig(population_size=10, generations=2, top_k=10, max_seed_frac=.2, elitism=1,
                           crossover_rate=1., mutation_rate=0., tournament_k=1),
        target_role=role, parent_seeds=seeds, failed_tombstones=[dead])

    class Evaluator:
        def evaluate(self, values, panel, label_col, horizon_s):
            return RoleEvalResult(role, 1., {}, "action_jaccard")

    def mutate(rng, node, *args, **kwargs):
        assert kwargs["target_type"] == roots
        return parse_expression(f"pos_part({node.col})", target_type=roots)

    def cross(rng, left, right, **kwargs):
        assert kwargs["target_type"] == roots
        return parse_expression(f"add_z({left.col}, {right.col}, 10)") if (
            left.col and right.col and left != right) else left

    def relay(summary):
        assert summary["failed_tombstones"] == [dead]
        return ["add_z(wdi,oir,5)", "oir", "wdi", "tanh_clip(wdi)", "tanh_clip(oir)"]

    monkeypatch.setattr(engine, "mutate_tree", mutate)
    monkeypatch.setattr(engine, "crossover_trees", cross)
    monkeypatch.setattr(engine, "random_tree", lambda *a, **kw: parse_expression("oir"))
    result = run_gp_search(cfg, dates, brief, relay_epochs=2, relay_callback=relay, role_evaluator=Evaluator())
    report = result.report
    assert report["parent_seeds_injected"] == seeds
    assert report["tombstone_skips"] == [dead, "add_z(wdi,oir,5)"]
    event, = report["relay_history"]
    assert event["deduped_tombstones"] == ["add_z(wdi,oir,5)"]
    assert event["injected"] == ["tanh_clip(wdi)", "tanh_clip(oir)"]
    assert report["rejected_seeds"][0]["expression"] == "mid_px"
    rows = {r["expression"]: r for r in report["validation_candidates"]}
    assert dead not in rows and rows["pos_part(oir)"]["lineage_parent_ids"] == ["A"]
    assert any(r["lineage_parent_ids"] == ["A", "B"] for r in rows.values())
    assert any(r["lineage_parent_ids"] == ["B"] for r in report["champions"])
    assert rows["oir"]["fitness"] == pytest.approx(.98)


@pytest.mark.parametrize("role,key", [
    ("predictive", "lag1_ret"), ("taker", "net_edge_bps"), ("maker_filter", "quality_gain_bps"),
    ("maker_fill_pred", "auc"), ("maker_toxicity", "avoidance_gain_bps"), ("arb_risk", "avoidance_gain_bps")])
def test_macro_diagnosis_train_only(role, key):
    parent = dict(node_id="p", expression="oir", train_metrics={key: 0., "val_ic": 99, "holdout": 99,
        "inner_val_gain": 99, "nested": {"val_x": 99}}, validation={"foo": 99},
        failed_siblings=[dict(expression="tanh_clip(wdi)", reason="validation 99")])
    lineage = dict(selected_parents=[parent], suggested_cross_partner=dict(parent, node_id="partner"))
    result = diagnose_parent_weaknesses(lineage, role)
    assert result["parents"][1]["bottlenecks"] == [key]
    assert result["failed_siblings"] == ["tanh_clip(wdi)"]
    prompt = build_macro_synthesis_prompt("flow", ["oir"], COLUMN_TYPES, lineage_context=lineage, target_role=role)
    assert "partner" in prompt and key in prompt and "tanh_clip(wdi)" in prompt
    assert all(token not in prompt for token in ("val_", "holdout", "validation", "99"))
    assert ("Return DIR only." if role in ("predictive", "taker") else "Return DIR|MAG only.") in prompt
    assert prompt == build_macro_synthesis_prompt("flow", ["oir"], COLUMN_TYPES, target_role=role,
                                                  parent_weaknesses=result)
    result["parents"][0].update(val_ic=99., holdout={"x": 99.})
    result["parents"][0]["train_metrics"].update(oos_ic=99.)
    assert prompt == build_macro_synthesis_prompt("flow", ["oir"], COLUMN_TYPES, target_role=role,
                                                  parent_weaknesses=result)


def test_pysr_role_guard(search_data, monkeypatch):
    cfg, dates, _ = search_data
    monkeypatch.setattr(pysr_search, "fit_native_ts_candidates",
                        lambda *args, **kwargs: [dict(equation="rv_60s", complexity=1)])
    brief = SearchBrief("roots", "flow", ["rv_60s", "oir"], 60)
    for role in ("maker_filter", "taker"):
        result = pysr_search.run_pysr_search(cfg, dates, brief, search_mode="native_ts", target_role=role)
        row, = result.report["validation_candidates"]
        assert (row.get("rejected") == "semantic type") == (role == "taker")
    with pytest.raises(ValueError):
        pysr_search.run_pysr_search(cfg, dates, brief, target_role="bad")


def test_campaign_external_probe_and_macro_rounds(search_data, tmp_path, monkeypatch):
    cfg, dates, split = search_data
    role = "maker_fill_pred"
    camp = orch.CampaignConfig(rounds=2, target_horizon_s=60, holdout_days=0, target_role=role,
        enable_dag_retriever=True, relay_epochs=2, population_size=12, generations=2,
        memory_path=tmp_path / "memory.json", emit_dir=tmp_path / "specs",
        pysr_search_mode="native_ts", enable_dag_macro_synthesis=True)
    memory = ResearchMemory(admitted_factors=[dict(name="parent", expression="rv_60s", columns=["rv_60s"])])
    dag = memory.get_dag()
    dag.record_failure("parent", role, "wdi", "weak")
    memory.set_dag(dag)
    memory.save(camp.memory_path)
    probe = adapter(tmp_path, role, days=split.inner_train)
    evaluate = probe.evaluate
    calls = []

    def train_only(values, panel, label, horizon):
        calls.append(set(panel["date"]))
        assert calls[-1] == set(split.inner_train)
        return evaluate(values, panel, label, horizon)

    monkeypatch.setattr(probe, "evaluate", train_only)
    monkeypatch.setattr(orch, "pysr_available", lambda: True)

    def mock_pysr(cfg, days, brief, **kwargs):
        assert kwargs["target_role"] == role and kwargs["search_mode"] == "native_ts"
        macro, = kwargs["macro_operators"]
        assert macro.spec.name == "squash"
        champion = pysr_search.PySRChampion("squash(oir)", {"oir": parse_expression("oir")}, None,
                                             (macro.spec,))
        row = dict(expression=champion.expr_str, columns=["oir"], validation={})
        return GPResult([champion], dict(champions=[row]))

    monkeypatch.setattr(orch, "run_pysr_search", mock_pysr)

    class LLM:
        def complete_json(self, system, prompt, *, tag):
            if tag.endswith("_plan"):
                return dict(backend="typed_gp" if tag == "camp_1_plan" else "pysr", theme="flow",
                            allowed_columns=["oir", "rv_60s", "wdi"], allowed_ops=["pos_part"],
                            seed_expressions=["wdi", "oir"])
            if "_relay_" in tag:
                assert json.loads(prompt.split("\n", 1)[1])["failed_tombstones"] == ["wdi"]
                return dict(seed_expressions=["wdi", "rv_60s"])
            if tag == "camp_2_macro":
                assert role in prompt and "bottlenecks" in prompt and "auc" in prompt
                macro = dict(name="squash", params=["x"], arg_types=["DIR"], return_type="DIR", body="tanh(x)")
                return dict(macros=[macro, dict(macro, name="broken", body="x ** 2")])
            assert tag.endswith("_distill")
            assert "validation" not in prompt and "holdout" not in prompt
            assert "auc" in prompt
            return dict(decisions=[dict(index=0, decision="admit", name="child", mechanism="flow",
                                        inspiration="queue imbalance")])

    first, second = orch.run_campaign(cfg, dates, camp, LLM(), role_evaluator=probe)["rounds"]
    assert calls
    report = first["search_report"]
    assert report["parent_seeds_injected"] == [dict(parent_id="parent", expression="rv_60s")]
    assert report["relay_history"][0]["injected"] == [] and report["tombstone_skips"] == ["wdi", "wdi"]
    champion = report["champions"][0]
    assert champion["validation"]["proxy"] and champion["train"]["auc"] == 1.
    assert champion["lineage_parent_ids"] == ["parent"]
    assert second["search_report"]["rejected_macros"][0]["name"] == "broken"
    assert second["admitted_items"][0]["expression"] == "squash(oir)"
    assert len(ResearchMemory.load(camp.memory_path).get_dag().edges) >= 1


def test_specific_champion_parents_override_round():
    panel = snapshots(DAYS[0])
    memory = ResearchMemory(admitted_factors=[dict(name=k, expression=k, columns=[k]) for k in ("oir", "wdi")])
    config = orch.CampaignConfig(target_role="maker_filter", target_horizon_s=60)
    retrieval = orch._CampaignDAG(config, memory, panel, "fwd_mid_ret_60s", {})
    item = dict(name="child", expression="pos_part(oir)", lineage_parent_ids=["oir", "missing"])
    report = dict(rejected_seeds=[dict(expression="wdi", reason="disabled", parent_id="wdi")])
    retrieval.record("r", ["oir", "wdi"], [item], [], report, {"child": np.maximum(0, panel["oir"].to_numpy())})
    assert retrieval.dag.nodes["child"].parent_ids == ["oir"]
    assert not retrieval.dag.failed_children_for_role("wdi", "maker_filter")
