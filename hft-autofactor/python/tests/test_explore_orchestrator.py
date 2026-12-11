"""Offline campaign integration tests. Only development partitions exist."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from hft_autofactor.explore.cli import main
from hft_autofactor.explore.complexity import audit_spec_complexity
from hft_autofactor.explore.gp import GPConfig, SearchBrief, run_gp_search
from hft_autofactor.explore.gp import engine, orchestrator as orch
from hft_autofactor.explore.gp.ast_node import parse_expression
from hft_autofactor.explore.gp.engine import GPResult
from hft_autofactor.explore.gp.fitness import PanelCache, _max_lib_corr
from hft_autofactor.explore.gp.llm_backend import (FileRelayBackend, PendingLLMResponseError,
    _complete_json_with_retry, extract_json_object)
from hft_autofactor.explore.gp.memory import (
    MAP_REWARD_DIMS, ResearchMemory, classify_column_domain, compute_pool_spectral_health, compute_slice_ic_blindspots)
from hft_autofactor.explore.gp.pysr_search import PySRChampion
from hft_autofactor.explore.registry import load_prototype_spec
from hft_autofactor.explore.screen import ScreenConfig
from test_explore_gp import make_day


def test_memory(tmp_path, monkeypatch):
    path = tmp_path / "nested/history.json"
    mem = ResearchMemory.load(path)
    flags = ["sign_consistent", "retention_pass", "plateau_pass", "quality_pass", "library_pass"]
    rows = [dict(expression="oir", **{flag: False}) for flag in flags]
    rows.extend([dict(expression="oir", rejected="column budget")] * 5)
    report = dict(pysr_effective_trials=1.5, gp_raw_evals=22, validation_candidates=rows)
    mem.record_round(round_id="r", backend="pysr", theme="flow", allowed_columns=["oir"],
        search_report=report, admitted_items=[dict(name="flow", expression="oir", columns=["oir"],
        val_ic=float("nan"))], vetoed_items=[dict(expression="wdi", columns=["wdi"], reason="turnover")],
        lessons="Focus on turnover")
    mem.save(path)
    mem = ResearchMemory.load(path)
    assert mem.total_effective_trials == 1.5 and mem.total_raw_evals == 22
    assert mem.column_stats["oir"] == dict(explored=1, admitted=1, rejected=8)
    assert mem.column_stats["wdi"]["rejected"] == 1
    assert [p["reason"] for p in mem.rejected_patterns[:7]] == [
        "llm_veto: turnover", "sign_flip", "low_retention", "plateau_fail", "quality_fail",
        "library_corr", "column_budget"]
    summary = mem.summarize_for_prompt(["oir", "wdi"], max_rejected=2)
    assert summary["underexplored_columns"] == ["wdi", "oir"]
    assert len(summary["recent_rejected"]) == 2 and summary["recent_admitted"][0]["val_ic"] is None
    assert summary["recent_lessons"] == ["Focus on turnover"]
    assert mem.summarize_for_prompt([], max_admitted=0)["recent_admitted"] == []
    def fail_replace(*args):
        raise OSError("interrupted")
    monkeypatch.setattr("hft_autofactor.explore.gp.memory.os.replace", fail_replace)
    mem.rounds.clear()
    with pytest.raises(OSError):
        mem.save(path)
    assert len(ResearchMemory.load(path).rounds) == 1 and list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("text", ['{"x":"}"}', '```json\n{"x":"}"}\n```', 'answer {"x":"}"} done'])
def test_extract(text):
    assert extract_json_object(text) == {"x": "}"}


def test_retry_and_relay(tmp_path):
    for invalid in ("no JSON", '{"x":oops}', '[{"x":1}]', "2"):
        with pytest.raises(ValueError):
            extract_json_object(invalid)
    calls = []
    def raw(system, prompt):
        calls.append(prompt)
        return "invalid" if len(calls) == 1 else "{}"
    assert _complete_json_with_retry(raw, "sys", "user") == {}
    assert "Return ONLY valid JSON" in calls[1]
    relay = FileRelayBackend(tmp_path)
    with pytest.raises(PendingLLMResponseError, match="plan_response.json"):
        relay.complete_json("system text", "user text", tag="plan")
    prompt = (tmp_path / "plan_prompt.md").read_text(encoding="utf-8")
    assert "system text" in prompt and "user text" in prompt
    (tmp_path / "plan_response.json").write_text('{"ready":true}')
    assert relay.complete_json("", "", tag="plan") == {"ready": True}


@pytest.fixture
def setup_campaign(tmp_path, small_cfg):
    dates = [f"202601{i:02d}" for i in range(1, 15)]
    for i, d in enumerate(dates[:-2]):
        path = small_cfg.parquet_path(d)
        path.parent.mkdir(parents=True)
        make_day(d, i + 100).write_parquet(path)
    campaign = orch.CampaignConfig(rounds=2, population_size=14, generations=2, target_horizon_s=60,
        holdout_days=2, relay_epochs=2, memory_path=tmp_path / "memory.json", emit_dir=tmp_path / "specs",
        auto_screen=True, screen_cfg=ScreenConfig(n_test_days=3))
    return small_cfg, dates, campaign


PLAN = dict(theme="conditional flow", allowed_columns=["oir", "rv_60s", "invalid"],
            allowed_ops=["gate_high", "ts_mean", "ts_delta"], seed_expressions=["oir", "gate_high(oir, rv_60s, 5)"])
DECISION = dict(index=0, decision="admit", name="Fwd-Flow", mechanism="flow persistence",
                inspiration="persistence in aggressive orders", simplified_expression="oir")


class FakeLLMBackend:
    def __init__(self):
        self.prompts = {}
    def complete_json(self, system_prompt, user_prompt, *, tag):
        self.prompts[tag] = user_prompt
        if tag.endswith("plan"):
            return dict(PLAN, backend="typed_gp" if tag.startswith("camp_1_") else "pysr")
        if "relay" in tag:
            return dict(seed_expressions=["bad", "ts_mean(oir, 10)"])
        rows = json.loads(user_prompt.split("\n", 1)[1])["champions"]
        return dict(decisions=[DECISION] + [dict(index=i, decision="veto", veto_reason="turnover")
                    for i in range(1, len(rows))], lessons="Review turnover")


def test_relay(setup_campaign):
    cfg, dates, _ = setup_campaign
    brief = SearchBrief("r", "flow", ["oir", "rv_60s"], target_horizon_s=60,
        allowed_ops=["ts_mean"], seed_expressions=["oir"],
        gp_config=GPConfig(generations=2, population_size=8, holdout_days=2))
    calls = []
    def callback(summary):
        calls.append(summary)
        return ["bad", "ts_mean(ts_mean(oir, 5), 10)"]
    baseline = run_gp_search(cfg, dates, brief)
    assert baseline == run_gp_search(cfg, dates, brief, relay_callback=callback)
    assert calls == []
    result = run_gp_search(cfg, dates, brief, relay_epochs=2, relay_callback=callback)
    assert len(calls) == 1 and calls[0]["generation"] == 1 and calls[0]["top_expressions"]
    event, = result.report["relay_history"]
    assert event["rejected"][0]["expression"] == "bad"
    assert event["injected"] == ["ts_mean(ts_mean(oir, 5), 10)"]
    assert event["injected"][0] in [r["expression"] for r in result.report["validation_candidates"]]
    with pytest.raises(ValueError, match="relay_epochs"):
        run_gp_search(cfg, dates, brief, relay_epochs=0)


def test_relay_includes_map_lambda_and_slice_blindspots(setup_campaign):
    cfg, dates, camp = setup_campaign
    llm = FakeLLMBackend()
    camp = replace(camp, fitness_mode="map", auto_screen=False, allowed_backends=("typed_gp",))
    orch.run_campaign(cfg, dates, camp, llm)
    relay = json.loads(llm.prompts["camp_1_relay_1"].split("\n", 1)[1])["epoch_summary"]
    assert len(relay["lambda_star"]) == 5
    assert relay["bottleneck_dim"] == MAP_REWARD_DIMS[np.argmax(relay["lambda_star"])]
    plan = json.loads(llm.prompts["camp_2_plan"].split("\n", 1)[1])
    assert plan["memory"]["pool_diagnostics"]["slice_ic_blindspots"]["intraday_session_ic"]
    json.dumps(plan, allow_nan=False)

    rows, vector = [], []
    for day in (1, 2):
        for inst in ("159915", "510300"):
            for t in range(30):
                third, offset = divmod(t, 10)
                reverse = third == 2 or (third == 1 and inst == "159915") or (third == 0 and day == 2)
                vector.append(10 * third + (9 - offset if reverse else offset))
                rows.append((day, inst, t, day * t))
    panel = pl.DataFrame(rows, schema=["date", "instrument", "ts_ms", "label"], orient="row")
    slices = compute_slice_ic_blindspots(panel, [-np.array(vector)], "label")
    assert slices["exchange_ic"]["szse"] < slices["exchange_ic"]["sse"]
    assert slices["volatility_regime_ic"]["high_vol"] < slices["volatility_regime_ic"]["low_vol"]
    assert slices["intraday_session_ic"] == dict(open=0., mid=0., close=-1.)
    assert slices["weakest_slice"] == "close"


def test_campaign(setup_campaign, monkeypatch):
    cfg, dates, camp = setup_campaign
    monkeypatch.setattr(orch, "pysr_available", lambda: False)
    llm = FakeLLMBackend()
    report = orch.run_campaign(cfg, dates, camp, llm)
    assert "unavailable" in report["rounds"][1]["backend_fallback_reason"]
    memory = ResearchMemory.load(camp.memory_path)
    assert len(memory.rounds) == 2
    summary = json.loads(llm.prompts["camp_2_plan"].split("\n", 1)[1])["memory"]
    assert summary["underexplored_columns"][0] not in PLAN["allowed_columns"]
    assert summary["recent_admitted"] and summary["total_effective_trials"] > 0
    assert any(row["reason"].startswith("llm_veto") for row in summary["recent_rejected"])
    assert [i["name"] for i in memory.admitted_factors] == ["gp_fwd_flow", "gp_fwd_flow_2"]
    for item in memory.admitted_factors:
        assert item["expression"] == "oir" and item["causality_ok"]
        assert item["screen_status"] and item["oos_ic"] is not None
        path = Path(item["spec_path"])
        assert load_prototype_spec(path).name == path.stem and audit_spec_complexity(path)["passed"]
    assert all(not cfg.parquet_path(d).exists() for d in dates[-2:])

    monkeypatch.setattr(orch, "pysr_available", lambda: True)
    def search(cfg, dates, brief, **options):
        assert brief.gp_config.seed == camp.seed + 3 and options["maxsize"] == camp.pysr_maxsize
        assert options["loss_mode"] == "block_icir" and options["target_mode"] == "session_rank_resid"
        assert set(options["extra_library_arrays"]) == {"gp_fwd_flow", "gp_fwd_flow_2"}
        node = PySRChampion("oir", {"oir": parse_expression("oir")}, {"oir": (0., 1.)})
        row = dict(expression="oir", columns=["oir"], validation=dict(mean_ic=.3, icir=1.))
        return GPResult([node], dict(champions=[row], pysr_effective_trials=1, gp_raw_evals=1))
    monkeypatch.setattr(orch, "run_pysr_search", search)
    result = orch.run_campaign(cfg, dates, replace(camp, rounds=1, auto_screen=False,
                                                   pysr_loss_mode="block_icir", pysr_target_mode="session_rank_resid"), llm)
    assert result["rounds"][0]["backend"] == "pysr"
    item = result["admitted_factors"][-1]
    assert load_prototype_spec(item["spec_path"]).name == item["name"]
    assert audit_spec_complexity(Path(item["spec_path"]))["passed"]


def test_cross_round_dynamic_library_closure(setup_campaign, monkeypatch):
    cfg, dates, camp = setup_campaign
    camp = replace(camp, fitness_mode="map", auto_screen=False, allowed_backends=("typed_gp",))
    expression = "ts_delta(oir, 5)"
    monkeypatch.setitem(DECISION, "simplified_expression", expression)
    seen = []

    def inspect_cache(*args, **kwargs):
        cache = PanelCache(*args, **kwargs)
        seen.append(list(cache.extra_library_arrays))
        if cache.extra_library_arrays:
            values = cache.evaluate(parse_expression(expression))
            np.testing.assert_allclose(cache.extra_library_arrays["gp_fwd_flow"], values, equal_nan=True)
            assert cache.library_r2(values) == pytest.approx(1.0, abs=1e-5)
            assert _max_lib_corr(values, cache) >= .99
        return cache

    monkeypatch.setattr(engine, "PanelCache", inspect_cache)
    llm = FakeLLMBackend()
    report = orch.run_campaign(cfg, dates, camp, llm)
    assert seen == [[], [], ["gp_fwd_flow"], []]
    assert report["rounds"][0]["admitted_items"][0]["expression"] == expression
    first = json.loads(llm.prompts["camp_1_plan"].split("\n", 1)[1])["memory"]["pool_diagnostics"]
    second = json.loads(llm.prompts["camp_2_plan"].split("\n", 1)[1])["memory"]["pool_diagnostics"]
    assert set(second) == {"domain_coverage", "window_coverage", "pool_spectral_health", "last_round_bottleneck",
                           "slice_ic_blindspots"}
    assert second["domain_coverage"]["book_imbalance"] == second["window_coverage"]["short"] == 1
    assert second["pool_spectral_health"]["n_factors"] == first["pool_spectral_health"]["n_factors"] + 1
    weights = report["rounds"][0]["search_report"]["final_lambda_star"]
    assert second["last_round_bottleneck"] == MAP_REWARD_DIMS[np.argmax(weights)]
    json.dumps(report, allow_nan=False)
    json.dumps(second, allow_nan=False)


def test_distill_mechanism_mismatch_veto(setup_campaign, monkeypatch):
    cfg, dates, camp = setup_campaign
    monkeypatch.setitem(DECISION, "expr_matches_mechanism", False)
    llm = FakeLLMBackend()
    report = orch.run_campaign(cfg, dates, replace(camp, rounds=1, auto_screen=False), llm)
    assert '"expr_matches_mechanism":true|false' in llm.prompts["camp_1_distill"]
    assert report["rounds"][0]["vetoed_items"][0]["reason"] == "mechanism_mismatch"
    assert report["admitted_factors"] == []
    assert list(camp.emit_dir.glob("*.py")) == []


def test_pool_diagnostics_and_spectral_health():
    columns = ["order_arrival_rate", "syn_iopv_px", "last_px", "book_avg_px_imb", "mkt_ofi_5", "rv_60s"]
    assert list(map(classify_column_domain, columns)) == [
        "cancel_sweep", "iopv_cross", "price_range", "book_imbalance", "trade_flow", "vol_liq"]
    a = np.array([1., -1., 1., -1.])
    b = np.array([1., 1., -1., -1.])
    health = compute_pool_spectral_health([a, b, np.ones(4)])
    assert health == dict(n_factors=2, spectral_entropy=1., cond_number=1.)
    duplicate = compute_pool_spectral_health([a, -2 * a])
    assert duplicate["spectral_entropy"] < health["spectral_entropy"]
    assert duplicate["cond_number"] == 1e12
    assert compute_pool_spectral_health([a, np.full(4, np.inf)]) == dict(
        n_factors=1, spectral_entropy=None, cond_number=None)

    memory = ResearchMemory()
    weights = [.1, .2, .3, .9, .1]
    memory.record_round(round_id="r", backend="typed_gp", theme="flow", allowed_columns=["oir", "wdi"],
                        search_report=dict(final_lambda_star=weights), vetoed_items=[], admitted_items=[
                            dict(expression="add_z(ts_mean(oir, 20), ts_mean(wdi, 100), 200)",
                                 columns=["oir", "wdi"])])
    assert memory.rounds[-1]["lambda_star"] == weights
    diagnostics = memory.summarize_for_prompt([], max_admitted=0, pool_spectral_health=health)["pool_diagnostics"]
    assert diagnostics == dict(domain_coverage=dict(book_imbalance=1, trade_flow=0, cancel_sweep=0,
                                                    iopv_cross=0, vol_liq=0, price_range=0),
                               window_coverage=dict(short=1, medium=1, long=1), pool_spectral_health=health,
                               last_round_bottleneck="r_div", slice_ic_blindspots=None)


def test_cli_manual_relay(setup_campaign, tmp_path, capsys):
    cfg, dates, camp = setup_campaign
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(out_root=str(cfg.out_root))))
    out = tmp_path / "report.json"
    args = ["gp-campaign", "--config", str(config), "--llm-backend", "file", "--rounds", "1",
            "--dates", ",".join(dates), "--holdout-days", "2", "--horizon", "60", "--population-size", "8",
            "--generations", "2", "--memory", str(camp.memory_path), "--emit-dir", str(camp.emit_dir),
            "--out", str(out)]
    assert main(args) == 3 and "provide JSON response" in capsys.readouterr().err
    relay = camp.emit_dir / "_llm_relay"
    assert (relay / "camp_1_plan_prompt.md").is_file()
    (relay / "camp_1_plan_response.json").write_text(json.dumps(dict(PLAN, backend="typed_gp")))
    (relay / "camp_1_distill_response.json").write_text(json.dumps(dict(decisions=[DECISION])))
    assert main(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["total_effective_trials"] > 0
    assert ResearchMemory.load(camp.memory_path).admitted_factors
    assert load_prototype_spec(next(camp.emit_dir.glob("*.py"))).name == "gp_fwd_flow"
