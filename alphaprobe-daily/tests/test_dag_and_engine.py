import json
import runpy

import numpy as np
import polars as pl
import pytest

from alphaprobe_daily.cli import main
from alphaprobe_daily.dag_retriever import (FactorNode, FactorDAG, DailyBayesianRetriever,
                                           train_metrics_only, format_lineage_context)
from alphaprobe_daily.engine import DailySearchBrief, DailyGPConfig, run_daily_gp_search
from alphaprobe_daily.llm_backend import FileRelayBackend, HeuristicDailyPlanner
from alphaprobe_daily.memory import ResearchMemory
from alphaprobe_daily.orchestrator import DailyCampaignConfig, run_daily_campaign
from alphaprobe_daily.panel import DailyPanel
from alphaprobe_daily.splits import HoldoutLockError


def frame(year, sign=1):
    rng = np.random.default_rng(year)
    x = rng.normal(size=(18, 32))
    y = .01 * (sign*x + rng.normal(scale=.15, size=x.shape))
    return pl.DataFrame(dict(trade_date=np.repeat([f"{year}-05-{i:02d}" for i in range(1,19)],32),
                             order_book_id=np.tile([f"S{i:02d}" for i in range(32)],18),
                             ret_1d=x.ravel(), ret_5d=(.5*x + rng.normal(size=x.shape)).ravel(),
                             num_trades=np.full(x.size, 20.), fwd_open_ret_5d=y.ravel(),
                             fwd_open_ret_1d=y.ravel()/5, is_tradable=np.ones(x.size,bool),
                             can_buy_t1_open=np.ones(x.size,bool)))


def test_dag_roundtrip_train_only():
    assert train_metrics_only({"ic": .4, "val_ic": .6, "x": {"OOS": 1, "holdout": 5}}) == {
        "ic": .4, "x": {}}
    dag = FactorDAG()
    for i, col in enumerate(["ret_1d", "ret_5d", "intraday_ret"]):
        n = FactorNode(str(i), col, col, (col,), ("price_trend",), 1,
                       ("0",) if i else (), 3-i, train_metrics={"validation_ic": 1})
        assert dag.add_node(n) == dag.add_node(n)
    dag.record_failure("0")
    dag = FactorDAG.from_dict(dag.to_dict())
    assert len(dag.nodes) == 3 and len(dag.children("0")) == 2
    assert dag.nodes["0"].failed_children == 1 and not dag.nodes["0"].train_metrics
    sel = DailyBayesianRetriever(sampling_strategy="top1_cross_pair").retrieve(
        dag, {"0": [1,2,3,4], "1": [4,3,2,1], "2": [2,4,1,3]})
    assert sel.parent_ids == ("0", "2") and sel.diversity == 1
    assert "intraday_ret" in format_lineage_context(dag, sel)


def test_frozen_search_tombstone_and_lock():
    train, val = DailyPanel.from_dataframe(frame(2023)), DailyPanel.from_dataframe(frame(2024,-1))
    brief = DailySearchBrief(1, "reversal", ["ret_1d", "ret_5d"], allowed_ops=[],
                             seed_expressions=["ret_1d", "ret_5d"], failed_tombstones=["ret_5d"],
                             gp_config=DailyGPConfig(population_size=3, generations=2))
    result = run_daily_gp_search(train, val, brief)
    assert result["n_evaluated"] == 1 and not result["champions"]
    candidate = result["candidates"][0]
    assert candidate["train_direction"] == 1 and not candidate["sign_consistent"]
    assert candidate["val_metrics"]["signed_mean_ic"] < 0
    val.dates = (*val.dates[:-1], "2025-01-02")
    with pytest.raises(HoldoutLockError):
        run_daily_gp_search(train, val, brief)


def test_plateau_cannot_refit_direction_on_neighbor():
    train, val = (DailyPanel.from_dataframe(frame(y)) for y in (2023, 2024))
    # Three-day averages always rise with stock id. One-day signals mostly fall.
    for panel in (train, val):
        scale = np.tile([-1., -1., 4.], 6)
        panel.data["ret_1d"][:] = scale[:, None] * np.arange(32)
        panel.data["fwd_open_ret_5d"][:] = -np.arange(32) / 1000
    brief = DailySearchBrief(1, "plateau", ["ret_1d"], allowed_ops=["ts_mean"],
                             seed_expressions=["ts_mean(ret_1d, 3)"],
                             gp_config=DailyGPConfig(population_size=1, generations=1))
    result = run_daily_gp_search(train, val, brief)
    row = result["candidates"][0]
    assert row["train_direction"] == -1 and row["val_metrics"]["signed_mean_ic"] == 1
    assert row["plateau_ics"]["ts_mean(ret_1d, 1)"] < 0
    assert not row["plateau_pass"] and not result["champions"]


def test_file_relay_and_disallowed_input(tmp_path):
    response = {"theme": "test", "allowed_columns": ["ret_1d", "fwd_open_ret_5d"],
                "seed_expressions": ["ret_1d", "fwd_open_ret_5d", "adj_close"]}
    (tmp_path / "response_1.json").write_text(json.dumps(response))
    planner = FileRelayBackend(tmp_path)
    brief = planner.plan(round_id=1, memory={}, lineage_context="", columns=["ret_1d"],
                         parents=[], config=DailyGPConfig(population_size=1, generations=1))
    assert brief.allowed_columns == ["ret_1d"]
    assert (tmp_path / "prompt_1.json").is_file()
    train, val = (DailyPanel.from_dataframe(frame(y)) for y in (2023, 2024))
    result = run_daily_gp_search(train, val, brief)
    assert result["candidates"][0]["expression"] == "ret_1d"


def test_multiround_memory_prototypes_and_cli(tmp_path):
    train, val = DailyPanel.from_dataframe(frame(2023)), DailyPanel.from_dataframe(frame(2024))
    cfg = DailyCampaignConfig(tmp_path, 2, DailyGPConfig(population_size=10, generations=2,
                                                       portfolio_top_k=5))
    outcome = run_daily_campaign(train, val, cfg, HeuristicDailyPlanner())
    assert outcome["prototypes"] and outcome["dag_size"] >= 2
    assert outcome["rounds"][0]["effective_trials"] > 0
    module = runpy.run_path(str(tmp_path / outcome["prototypes"][0]))
    assert module["compute"](val).shape == (18,32)
    memory = ResearchMemory(tmp_path / "memory.json")
    assert len(memory.data["rounds"]) == 2 and memory.get_dag().edges
    assert "val_metrics" not in memory.path.read_text()
    assert memory.summarize_for_prompt()["domain_coverage"]["price_trend"] > 0
    assert (tmp_path / "report.md").is_file()
    for year in (2023, 2024):
        frame(year).write_parquet(tmp_path / f"panel_{year}.parquet")
    main(["smoke", "--panel-dir", str(tmp_path), "--output-dir", str(tmp_path / "cli"),
          "--rounds", "2", "--population", "8", "--generations", "2"])
    summary = json.loads((tmp_path / "cli" / "summary.json").read_text())
    assert len(summary["rounds"]) == 2 and summary["prototypes"]


def style_frame(year, sign=1):
    df = frame(year, sign)
    rng = np.random.default_rng(year + 11)
    return df.with_columns(
        pl.Series("barra_size", rng.normal(size=df.height)),
        pl.Series("barra_liquidity", rng.normal(size=df.height)),
        pl.lit("A").alias("industry_code"), pl.lit(True).alias("in_csi500"),
        pl.lit(True).alias("in_csi1000"), pl.lit(4e7).alias("turnover_20d_mean"),
        (10 + pl.col("ret_1d")).alias("adj_close"),
        *[pl.col("ret_1d").alias(c) for c in ("ep_ratio_ttm", "book_to_market_ratio_lf",
          "log_turnover", "turnover_rate", "hl_range", "amihud_1d")])


@pytest.mark.parametrize("cost,positive", [(0., True), (500., False)])
def test_net_fitness_and_barra(cost, positive):
    train, val = (DailyPanel.from_dataframe(style_frame(y)) for y in (2023, 2024))
    cfg = DailyGPConfig(population_size=1, generations=1, portfolio_top_k=5,
                        require_positive_net_excess=True, neutralize_mode="barra_ind",
                        cost_bps_oneway=cost)
    brief = DailySearchBrief(1, "net", ["ret_1d"], allowed_ops=[],
                             seed_expressions=["ret_1d"], gp_config=cfg)
    row = run_daily_gp_search(train, val, brief)["candidates"][0]
    m = row["train_metrics"]
    assert (m["topk_net_excess_ann"] > 0) == positive
    assert row["net_pass"] == positive
    assert np.isfinite(row["val_metrics"]["style_corr_size"])
    expected = abs(m["icir"]) + .35*max(0, m["topk_net_sharpe"]) - cfg.lambda_comp
    assert row["train_qual_score"] == pytest.approx(expected if positive else expected-.1)


def test_benchmark_cli_frozen_sign(tmp_path):
    from datetime import date, timedelta

    # Give even the longest momentum window enough history for a Train fit.
    prefix = style_frame(2023).head(32)
    prefix = pl.concat([prefix.with_columns(
        pl.lit((date(2023, 1, 1) + timedelta(days=i)).isoformat()).alias("trade_date"),
        (pl.col("adj_close") + .01*i).alias("adj_close")) for i in range(120)])
    for year in (2023, 2024):
        df = style_frame(year, 1 if year == 2023 else -1)
        if year == 2023:
            df = pl.concat([prefix, df])
        df.write_parquet(tmp_path / f"panel_{year}.parquet")
    (tmp_path / "panel_2025.parquet").write_bytes(b"locked")
    out = tmp_path / "bench"
    main(["benchmark", "--panel-dir", str(tmp_path), "--output-dir", str(out),
          "--universes", "csi500", "csi1000", "all_a_liquid", "--horizon", "5", "--top-k", "4"])
    rows = json.loads((out / "benchmark_summary.json").read_text(encoding="utf-8"))["results"]
    assert len(rows) == 3*9*2
    assert {r["neutralize_mode"] for r in rows} == {"none", "barra_ind"}
    for row in rows:
        assert row["val_metrics"]["direction"] == row["train_direction"]
        assert row["val_metrics"]["n_days"] > 0
        if not row["expression"].startswith("ts_log_ret"):
            assert row["val_metrics"]["signed_mean_ic"] < 0
    report = (out / "benchmark_report.md").read_text(encoding="utf-8")
    assert "style_corr_liquidity" in report and "barra_ind" in report and "raw" in report


def test_step_file_relay_resume(tmp_path, capsys):
    from alphaprobe_daily.llm_backend import PendingLLMResponseError

    for year in (2023, 2024):
        style_frame(year).write_parquet(tmp_path / f"panel_{year}.parquet")
    out = tmp_path / "search"
    relay = out / "relay"
    args = ["campaign", "--panel-dir", str(tmp_path), "--output-dir", str(out),
            "--planner", "file", "--step-file-relay", "--neutralize", "barra_ind",
            "--require-positive-net-excess", "--population", "3", "--generations", "1",
            "--top-k", "5", "--rounds", "1"]
    for rid in (1, 2):
        prompt = relay / f"prompt_{rid}.json"
        response = relay / f"response_{rid}.json"
        assert PendingLLMResponseError(prompt).response_path == response
        with pytest.raises(PendingLLMResponseError) as pending:
            FileRelayBackend(relay).complete("{}", rid)
        assert (pending.value.prompt_path, pending.value.response_path) == (prompt, response)
        with pytest.raises(SystemExit) as stop:
            main(args)
        assert stop.value.code == 10
        lines = capsys.readouterr().out.splitlines()
        assert f"PENDING_RELAY_PROMPT={prompt}" in lines
        assert f"PENDING_RELAY_RESPONSE={response}" in lines
        request = json.loads(prompt.read_text())
        assert request["memory"]["rounds"] == rid-1 and "val_metrics" not in prompt.read_text()
        assert request["neutralize_mode"] == "barra_ind" and request["require_positive_net_excess"]
        response.write_text(json.dumps(dict(theme="test", allowed_columns=["ret_1d"],
                                            seed_expressions=["ret_1d"])))
        main(args)
        assert len(json.loads((out / "memory.json").read_text())["rounds"]) == rid
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [r["round_id"] for r in summary["rounds"]] == [1, 2]
    assert summary["gp_config"]["neutralize_mode"] == "barra_ind"
    assert (out / "report.md").read_text(encoding="utf-8").count("## Round ") == 2
    assert summary["prototypes"]
    assert runpy.run_path(str(out / summary["prototypes"][0]))["PROTOTYPE"]["neutralize_mode"] == "barra_ind"


def test_codex_subscription(monkeypatch):
    import os
    from types import SimpleNamespace
    from alphaprobe_daily.llm_backend import CodexCLIBackend

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    def fake_run(cmd, **kwargs):
        assert cmd[1:4] == ["exec", "--sandbox", "read-only"]
        assert cmd[-5:] == ["-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="high"', "-"]
        assert "OPENAI_API_KEY" not in kwargs["env"] and kwargs["input"] == "prompt"
        return SimpleNamespace(stdout="{}")
    monkeypatch.setattr("subprocess.run", fake_run)
    assert CodexCLIBackend().complete("prompt", 1) == "{}"
    assert os.environ["OPENAI_API_KEY"] == "dummy"
