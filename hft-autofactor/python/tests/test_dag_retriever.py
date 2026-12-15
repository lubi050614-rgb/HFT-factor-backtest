"""Offline role scoring, train-only lineage, and campaign provenance on synthetic 3s panels."""
from dataclasses import replace
import json

import numpy as np
import polars as pl
import pytest

from hft_autofactor.eval.gating import TrialLedger
from hft_autofactor.explore.gp import orchestrator as orch
from hft_autofactor.explore.gp.ast_node import allowed_root_types_for_role, parse_expression
from hft_autofactor.explore.gp.dag_retriever import (
    FactorDAG, FactorNode, FactorRole, HFTBayesianRetriever, ast_jaccard_distance, ast_token_set,
    format_lineage_context, get_role_evaluator)
from hft_autofactor.explore.gp.fitness import split_gp_dates
from hft_autofactor.explore.gp.memory import ResearchMemory
from hft_autofactor.explore.gp.pysr_search import PySRChampion
from hft_autofactor.explore.gp.types import ColType
from test_explore_gp import make_day


def factor(key, q=1., domain="book", root="directional"):
    node = FactorNode(key, key, key, root, [key], [domain])
    for role in FactorRole:
        mode = "value_corr" if role == FactorRole.PREDICTIVE else "action_jaccard"
        node.role_scores[role.value] = dict(qual_score=q, train_metrics=dict(mean_ic=q / 100),
                                            div_mode=mode, slice_bonus=0.5)
    return node


def test_train_only_scoring_lineage_and_serialization():
    dag = FactorDAG()
    root = dag.add_node(factor("oir"))
    dag.add_node(factor("wdi", 1.5), parent_ids=["oir"])
    dag.record_failure("wdi", "predictive", "bad", "turnover")
    retriever = HFTBayesianRetriever(sampling_strategy="top1_cross_pair")
    before = retriever.select(dag, "predictive")
    context = format_lineage_context(dag, before)
    assert context["selected_parents"][0]["node_id"] == "wdi"
    forbidden = dict(val_ic=50., val_icir=-100., oos_ic=42., screen_passed=True, dev_test=1., holdout=1.)
    for node in dag.nodes.values():
        node.role_scores["predictive"].update(forbidden, behavior_vector=np.arange(4))
        node.role_scores["predictive"]["train_metrics"].update(forbidden)
    dag.failed_children_for_role("wdi", "predictive")[0].update(forbidden)
    root.val_ic = -1.
    after = retriever.select(dag, "predictive")
    assert after == before
    assert format_lineage_context(dag, after) == context
    serialized = json.dumps(dag.to_dict(), allow_nan=False)
    for key in forbidden:
        assert key not in json.dumps(context) and key not in serialized
    snapshot = json.loads(serialized)
    snapshot["nodes"]["wdi"].update(forbidden)
    snapshot["edges"][0].update(forbidden)
    restored = FactorDAG.from_dict(snapshot)
    assert retriever.select(restored, "predictive") == before
    assert format_lineage_context(restored, after) == context


def test_dag_dedup_trace_failures_and_ast():
    dag = FactorDAG.from_admitted_factors([
        dict(name="a", expression="add_z(oir, wdi, 5)"),
        dict(name="b", expression="add_z(wdi,oir,5)")])
    assert list(dag.nodes) == ["a"] and dag.nodes["a"].depth == 0
    dag.add_node(factor("x"), parent_ids=["a"])
    dag.add_node(factor("y"), parent_ids=["x", "a", "x"], role="taker", round_id="2")
    assert dag.nodes["y"].depth == 2 and len(dag.edges) == 3
    assert dag.children_for_role("a", "taker") == [dag.nodes["y"]]
    assert [n["node_id"] for n in dag.ancestral_trace("y")] == ["a", "x", "y"]
    dag.nodes["a"].parent_ids.append("y")
    assert len(dag.ancestral_trace("y")) == 3
    assert len(dag.ancestral_trace("y", max_hops=0)) == 1
    for i in range(25):
        dag.record_failure("x", "taker", str(i), "veto")
    assert [f["expression"] for f in dag.failed_children_for_role("x", "taker")] == list(map(str, range(5, 25)))
    assert not dag.failed_children_for_role("x", "predictive")
    assert ast_token_set("ts_mean(oir, 20)") == {"ts_mean", "oir"}
    assert ast_jaccard_distance("ts_mean(oir, 10)", "ts_mean(wdi, 5)") == pytest.approx(2 / 3)
    assert ast_jaccard_distance("oir + wdi", "oir - wdi") > 0


def test_sampling_temperature_and_pair():
    dag = FactorDAG()
    retriever = HFTBayesianRetriever()
    assert retriever.select(dag, "taker") is None
    for key, q, domain in [("a", 4, "book"), ("b", 3, "book"), ("c", 2, "flow"), ("d", 1, "flow")]:
        dag.add_node(factor(key, q, domain))
    cold, warm = [replace(retriever, temperature=t).select(dag, "predictive", seed=987) for t in (.1, 10)]
    assert sum(cold.posterior_probs.values()) == pytest.approx(1.)
    assert cold.posterior_probs["a"] > warm.posterior_probs["a"] > .25
    assert warm == replace(retriever, temperature=10).select(dag, "predictive", seed=987)
    expected = np.random.default_rng(987).choice(list("abcd"), p=list(warm.posterior_probs.values()))
    assert warm.selected_node_ids == [expected]

    # Give every node the same nearest-neighbor correlation so quality sets the order.
    basis = np.linalg.qr(np.random.default_rng(43).normal(size=(500, 4)))[0]
    vectors = dict(zip("abcd", basis.T))
    vectors["c"] = -0.4 * vectors["a"] + vectors["c"]
    vectors["d"] = 0.4 * vectors["b"] + vectors["d"]
    pair = HFTBayesianRetriever(sampling_strategy="top1_cross_pair")
    selection = pair.select(dag, "predictive", behavior_vectors=vectors)
    assert sorted(selection.posterior_probs, key=selection.posterior_probs.get, reverse=True) == list("abcd")
    assert selection.selected_node_ids == ["a"]
    assert selection.partner_node_id == "d"
    assert format_lineage_context(dag, selection)["suggested_cross_partner"]["node_id"] == "d"
    assert pair.select(dag, "predictive").partner_node_id is None


def test_role_specific_prior_and_child_evidence():
    dag = FactorDAG()
    node = dag.add_node(factor("a"))
    r = HFTBayesianRetriever()
    prior, likelihood, post = r.score_nodes(dag, "predictive")
    assert prior == {"a": .5} and likelihood == {"a": .75} and post == {"a": 1.}
    for depth in range(1, 4):
        node.depth = depth
        assert r.score_nodes(dag, "taker")[0]["a"] == pytest.approx(.5 * .75**depth)
    node.depth = 0
    for count in range(1, 4):
        dag.increment_retrieval("a", "taker")
        assert r.score_nodes(dag, "taker")[0]["a"] == pytest.approx(.5 * .8**count)
        assert r.score_nodes(dag, "predictive")[0] == prior
    for count in range(1, 5):
        dag.record_failure("a", "taker", "bad", "veto")
        assert r.score_nodes(dag, "taker")[1]["a"] == pytest.approx(1.5 / (2 + count))
    dag.add_node(factor("b", 5), parent_ids=["a"], role="taker")
    assert r.score_nodes(dag, "taker")[1]["a"] == pytest.approx((1.5 + 4) / 7)
    assert r.score_nodes(dag, "predictive")[1]["a"] == .75
    assert dag.edges[0].delta_qual == 4


def test_residual_corr_slice_bonus_and_missing_values():
    dag = FactorDAG()
    for key in ("a", "b"):
        node = dag.add_node(factor(key))
        node.role_scores["maker_fill_pred"]["div_mode"] = "residual_corr"
    r = HFTBayesianRetriever()
    vectors = dict(a=np.array([1., 2., 3., np.nan]), b=np.array([-1., -2., -3., 99.]))
    _, likelihood, _ = r.score_nodes(dag, "maker_fill_pred", behavior_vectors=vectors)
    assert max(likelihood.values()) < 1e-12
    _, likelihood, post = r.score_nodes(dag, "maker_fill_pred", weakest_slice_scores=dict(a=1., b=0.))
    assert likelihood == dict(a=1., b=.5)
    assert post["a"] == pytest.approx(2 / 3)
    assert r.score_nodes(dag, "maker_fill_pred", weakest_slice_scores=dict(a=np.nan))[1]["a"] == .75


@pytest.mark.parametrize("role", ["taker", "maker_filter"])
def test_action_redundancy_despite_low_correlation(role):
    dag = FactorDAG()
    dag.add_node(factor("a"))
    dag.add_node(factor("b"))
    a, b = np.random.default_rng(4).normal(size=(2, 1000))
    assert abs(np.corrcoef(a, b)[0, 1]) < .2
    mask = a > 2
    r = HFTBayesianRetriever()
    _, likelihood, posterior = r.score_nodes(dag, role, behavior_vectors=dict(a=a, b=b),
                                              trigger_masks=dict(a=mask, b=mask.copy()))
    assert likelihood == {"a": 0., "b": 0.}
    assert posterior == {"a": .5, "b": .5}
    _, fallback, _ = r.score_nodes(dag, role, behavior_vectors=dict(a=a, b=b), trigger_masks=dict(a=mask))
    assert min(fallback.values()) > .6


@pytest.mark.parametrize("role", list(FactorRole))
def test_physical_root_and_eligibility(role):
    target = allowed_root_types_for_role(role)
    assert parse_expression("gate_high(oir, rv_60s, 5)", target_type=target).out_type == ColType.DIR
    with pytest.raises(ValueError):
        parse_expression("mid_px", target_type=target)
    dag = FactorDAG()
    for kind in (ColType.DIR, ColType.MAG, ColType.PX):
        dag.add_node(factor(kind.name, root=kind.value))
    dag.add_node(factor("missing")).role_scores.clear()
    dag.add_node(factor("nan")).role_scores[role]["qual_score"] = np.nan
    eligible = HFTBayesianRetriever().score_nodes(dag, role)[0]
    if role in ("predictive", "taker"):
        assert set(eligible) == {"DIR"}
        with pytest.raises(ValueError):
            parse_expression("rv_60s", target_type=target)
    else:
        assert set(eligible) == {"DIR", "MAG"}
        assert parse_expression("pos_part(oir)", target_type=target).out_type == ColType.MAG


@pytest.mark.parametrize("opts", [
    dict(target_role="px"), dict(enable_dag_retriever=1), dict(dag_sampling_strategy="random"),
    dict(dag_temperature=0), dict(dag_temperature=np.nan), dict(dag_omega=-.1), dict(dag_gamma=1.1)])
def test_config_validation(opts):
    with pytest.raises(ValueError):
        orch.CampaignConfig(**opts)


def test_default_prompts_and_role_questions():
    assert orch.CampaignConfig().target_role == "predictive" and not orch.CampaignConfig().enable_dag_retriever
    brief = orch.SearchBrief("round", "flow", ["oir", "wdi"])
    rows = [dict(expression="oir", train=dict(ac1=.1, val_ic=99.), validation=dict(icir=9.))]
    legacy = orch.build_distill_prompt(brief, "typed_gp", rows)
    assert "Does validation support plateau robustness?" in legacy and "lineage_context" not in legacy
    questions = set()
    for role in FactorRole:
        prompt = orch.build_distill_prompt(brief, "typed_gp", rows, lineage_context={}, target_role=role)
        question, data = prompt.split("\n", 1)
        questions.add(question)
        assert json.loads(data)["champions"] == [dict(expression="oir", train=dict(ac1=.1))]
        assert json.loads(data)["target_role"] == role
    assert len(questions) == len(FactorRole)
    with pytest.raises(ValueError):
        allowed_root_types_for_role("unknown")


@pytest.fixture
def training():
    rng = np.random.default_rng(17)
    parts = []
    for day in range(5):
        for inst in ("159915", "510300"):
            x = np.convolve(rng.normal(size=600), np.ones(5), mode="same")
            x[40::100] *= 10
            y = (x + rng.normal(size=len(x))) * .0001
            x[4], y[9] = np.nan, np.inf
            parts.append(pl.DataFrame(dict(date=day, instrument=inst, ts_ms=np.arange(len(x)) * 3000,
                                           x=x, label=y, spread_bps=1.5)))
    return pl.concat(parts)


@pytest.mark.parametrize("role, mode, key", [
    ("predictive", "value_corr", "lag1_ret"), ("taker", "action_jaccard", "net_edge_bps"),
    ("maker_filter", "action_jaccard", "quality_gain_bps"),
    ("maker_fill_pred", "residual_corr", "auc"), ("maker_toxicity", "action_jaccard", "alert_rate"),
    ("arb_risk", "action_jaccard", "alert_rate")])
def test_role_evaluator(training, role, mode, key):
    x = training["x"].to_numpy()
    evaluator = get_role_evaluator(role)
    result = evaluator.evaluate(x, training, "label", 60)
    assert result.role == role and result.div_mode == mode and key in result.train_metrics
    assert np.isfinite(result.qual_score) and np.isfinite(list(result.train_metrics.values())).all()
    assert np.linalg.norm(result.behavior_vector) == pytest.approx(1)
    m = result.train_metrics
    if role == "predictive":
        assert result.qual_score == pytest.approx(abs(m["icir"]) * m["lag1_ret"] * m["turn_match"] * m["sign_agree"])
        assert result.qual_score > 0
    if mode == "action_jaccard":
        assert result.trigger_mask.dtype == bool and result.trigger_mask.any()
    if key == "alert_rate":
        assert m[key] == pytest.approx(.1, abs=.001) and result.qual_score > 0
    empty = evaluator.evaluate(np.full_like(x, np.nan), training, "label", 60)
    json.dumps(empty.score_dict(), allow_nan=False)


def test_taker_prefix_and_cost(training):
    evaluator = get_role_evaluator("taker")
    x = training["x"].to_numpy()
    full = evaluator.evaluate(x, training, "label", 60)
    prefix = evaluator.evaluate(x[:375], training.head(375), "label", 60)
    np.testing.assert_array_equal(prefix.trigger_mask, full.trigger_mask[:375])
    assert not full.trigger_mask.reshape(-1, 600)[:, :20].any()
    fallback = evaluator.evaluate(x, training.drop("spread_bps"), "label", 60)
    assert full.train_metrics["net_edge_bps"] - fallback.train_metrics["net_edge_bps"] == pytest.approx(.5)


def test_fill_events_do_not_cross_sessions(training):
    qty = np.tile([10., 10., 4., 10., 10.], training.height // 5)
    qty[599::600] = 20.  # A spurious 50% drop if a session boundary is crossed.
    panel = training.with_columns(pl.Series("bid1_qty", qty), pl.lit(10.).alias("ask1_qty"))
    x = np.tile([0., 1., 0., 0., 0.], training.height // 5)
    result = get_role_evaluator("maker_fill_pred").evaluate(x, panel, "label", 60)
    assert result.train_metrics["auc"] == 1.
    assert result.train_metrics["brier_skill"] == pytest.approx(1.)
    assert result.train_metrics["fill_rate"] == pytest.approx(120 / 599)


def test_cross_pair_campaign_rehydrates_only_current_training_data():
    panel = make_day("20260101", 121).sort("date", "instrument", "ts_ms")
    memory = ResearchMemory(admitted_factors=[
        dict(name="book", expression="oir", columns=["oir"]),
        dict(name="vol", expression="rv_60s", columns=["rv_60s"])])
    dag = memory.get_dag()
    dag.add_node(factor("missing_prototype", 100.))
    memory.set_dag(dag)
    cfg = orch.CampaignConfig(target_horizon_s=60, target_role="maker_toxicity",
                              enable_dag_retriever=True, dag_sampling_strategy="top1_cross_pair")
    retrieval = orch._CampaignDAG(cfg, memory, panel, "fwd_mid_ret_60s", {})
    lineage, provenance = retrieval.retrieve(42)
    assert set(provenance["parent_ids"]) == set(provenance["retrieval_posterior"]) == {"book", "vol"}
    assert lineage["suggested_cross_partner"]["retrieval_count"] == 1
    item = dict(name="child", expression="wdi", columns=["wdi"])
    retrieval.record("r", provenance["parent_ids"], [item], [], {}, {"child": panel["wdi"].to_numpy()})
    assert {e.parent_id for e in retrieval.dag.edges} == {"book", "vol"}
    assert retrieval.dag.nodes["child"].depth == 1


def test_scaled_pysr_role_review():
    panel = make_day("20260101", 121).sort("date", "instrument", "ts_ms")
    cfg = orch.CampaignConfig(target_horizon_s=60, target_role="maker_filter", enable_dag_retriever=True)
    retrieval = orch._CampaignDAG(cfg, ResearchMemory(), panel, "fwd_mid_ret_60s", {})
    brief = orch.SearchBrief("r", "book", ["oir", "wdi"], 60)
    champion = PySRChampion("oir + wdi", {k: parse_expression(k) for k in brief.allowed_columns},
                             {"oir": (1., 2.), "wdi": (-1., 3.)})
    row = dict(expression=champion.expr_str, validation=dict(icir=1e6))
    reviewed, = retrieval.review_rows(brief, "pysr", [row], [champion])
    values = (panel["oir"].to_numpy() - 1) / 2 + (panel["wdi"].to_numpy() + 1) / 3
    expected = get_role_evaluator("maker_filter").evaluate(values, panel, "fwd_mid_ret_60s", 60)
    assert reviewed["train"] == dict(expected.train_metrics, qual_score=expected.qual_score)
    assert "validation" not in reviewed


def test_magnitude_simplification_requires_compatible_role(tmp_path):
    brief = orch.SearchBrief("r", "book", ["oir", "rv_60s"], 60)
    node = parse_expression("oir")
    decision = dict(mechanism="risk", inspiration="volatility", simplified_expression="rv_60s")
    for role, expected in (("taker", "oir"), ("arb_risk", "rv_60s")):
        _, expr, columns = orch._emit(node, decision, brief, "typed_gp", tmp_path / f"{role}.py",
                                      allowed_root_types_for_role(role))
        assert expr == expected and columns == [expected]


class MockReview:
    def __init__(self):
        self.prompts = {}

    def complete_json(self, system_prompt, user_prompt, *, tag):
        data = json.loads(user_prompt.split("\n", 1)[1])
        self.prompts[tag] = data
        if tag.endswith("plan"):
            return dict(backend="typed_gp", theme="conditional flow", allowed_columns=["oir", "rv_60s"],
                        allowed_ops=["gate_high", "ts_mean", "ts_delta"],
                        seed_expressions=["oir", "gate_high(oir, rv_60s, 5)", "bad_seed"])
        assert data["champions"] and "qual_score" in data["champions"][0]["train"]
        return dict(decisions=[dict(index=0, decision="admit", name="new_signal", mechanism="flow",
                                    inspiration="order pressure", simplified_expression="oir")])


def test_v1_migration_campaign_and_provenance(tmp_path, small_cfg):
    dates = [f"202601{i:02d}" for i in range(1, 15)]
    campaign = orch.CampaignConfig(rounds=1, target_horizon_s=60, holdout_days=2, population_size=14,
        generations=2, emit_dir=tmp_path / "specs", memory_path=tmp_path / "history.json",
        enable_dag_retriever=True, target_role="maker_filter")
    for i, day in enumerate(dates[:-2]):
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        make_day(day, i + 100).write_parquet(path)
    legacy = dict(name="old", expression="rv_60s", columns=["rv_60s"], val_ic=.9, val_icir=10,
                  oos_ic=.5, screen_passed=True)
    campaign.memory_path.write_text(json.dumps(dict(version=1, admitted_factors=[legacy])))
    memory = ResearchMemory.load(campaign.memory_path)
    assert memory.version == 2 and memory.dag["nodes"]["old"]["root_type"] == "magnitude"
    assert memory.get_dag().nodes["old"].role_scores == {}
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    llm = MockReview()
    report = orch.run_campaign(small_cfg, dates, campaign, llm, ledger=ledger)
    memory = ResearchMemory.load(campaign.memory_path)
    dag = memory.get_dag()
    assert dag.nodes["old"].role_retrieval_counts == {"maker_filter": 1}
    assert dag.nodes["new_signal"].parent_ids == ["old"]
    assert dag.nodes["new_signal"].role_scores["maker_filter"]["div_mode"] == "action_jaccard"
    assert [(e.role, e.round_id, e.child_id) for e in dag.edges] == [("maker_filter", "camp_1", "new_signal")]
    failures = dag.failed_children_for_role("old", "maker_filter")
    assert failures[0]["expression"] == "bad_seed"
    assert len(failures) == 1 + len(report["rounds"][0]["vetoed_items"])
    entry = [json.loads(line) for line in ledger.path.read_text().splitlines()][-1]
    assert entry["stage"] == "explore_campaign_llm"
    assert entry["params"]["target_role"] == report["rounds"][0]["target_role"] == "maker_filter"
    assert entry["params"]["parent_ids"] == report["rounds"][0]["parent_ids"] == ["old"]
    assert entry["metrics"]["retrieval_posterior"] == report["rounds"][0]["retrieval_posterior"] == {"old": 1.}
    split = split_gp_dates(dates, holdout_days=2)
    train = pl.concat([pl.read_parquet(small_cfg.parquet_path(day)) for day in split.inner_train])
    expected = get_role_evaluator("maker_filter").evaluate(train["rv_60s"].to_numpy(), train, "fwd_mid_ret_60s", 60)
    assert expected.score_dict() == dag.nodes["old"].role_scores["maker_filter"]
    for prompt in llm.prompts.values():
        assert prompt["lineage_context"]["selected_parents"][0]["train_metrics"] == expected.train_metrics
        for key in ("val_ic", "oos_ic", "screen_passed", "validation", "dev_test", "holdout"):
            assert key not in json.dumps(prompt)

    # Reload the emitted prototype and change all legacy diagnostics before repeating selection.
    arrays = {"new_signal": train["oir"].to_numpy()}
    def retrieve():
        return orch._CampaignDAG(campaign, memory, train, "fwd_mid_ret_60s", arrays).retrieve(44)
    before = retrieve()
    for item in memory.admitted_factors:
        item.update(val_ic=-99., val_icir=900., oos_ic=1., screen_passed=False)
    assert retrieve() == before
    memory.save(campaign.memory_path)
    orch.run_campaign(small_cfg, dates, campaign, llm, ledger=ledger)
    assert llm.prompts["camp_2_plan"]["lineage_context"] == before[0]
    assert len(ResearchMemory.load(campaign.memory_path).get_dag().nodes) == 2


def test_cold_start_and_veto_round(tmp_path, small_cfg):
    dates = [f"202602{i:02d}" for i in range(1, 15)]
    for i, day in enumerate(dates[:-2]):
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        make_day(day, i + 100).write_parquet(path)
    campaign = orch.CampaignConfig(rounds=2, target_horizon_s=60, holdout_days=2, population_size=14,
        generations=2, emit_dir=tmp_path / "specs", memory_path=tmp_path / "memory.json",
        enable_dag_retriever=True)

    class VetoSecond(MockReview):
        def complete_json(self, system_prompt, user_prompt, *, tag):
            answer = super().complete_json(system_prompt, user_prompt, tag=tag)
            if tag == "camp_2_distill":
                return dict(decisions=[dict(index=0, decision="veto", veto_reason="turnover")])
            return answer

    llm = VetoSecond()
    report = orch.run_campaign(small_cfg, dates, campaign, llm)
    assert report["rounds"][0]["parent_ids"] == []
    assert report["rounds"][1]["parent_ids"] == ["new_signal"]
    dag = ResearchMemory.load(campaign.memory_path).get_dag()
    assert any(f["reason"] == "turnover" for f in dag.failed_children_for_role("new_signal", "predictive"))
