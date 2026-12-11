import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from hft_autofactor.config import PipelineConfig
from hft_autofactor.eval.gating import TrialLedger, deflated_sharpe_pvalue
from hft_autofactor.explore import HoldoutConfig, HoldoutLockedError, evaluate_holdout
from hft_autofactor.explore.cli import main
from hft_autofactor.explore.holdout import _dsr
from hft_autofactor.explore.layout import explore_root, panel_path


DATES = [f"202607{i:02}" for i in range(1, 10)]
LAB = "fwd_mid_ret_15s"


@pytest.fixture
def cfg(tmp_path):
    cfg = PipelineConfig({}, tmp_path, tmp_path / "engine")
    rng = np.random.default_rng(44)
    for i, date in enumerate(DATES):
        if i == 4:  # embargo partition deliberately absent
            continue
        a, b, noise = rng.normal(size=(3, 100))
        panel = pl.DataFrame(dict(date=[date] * 100, instrument=["A", "B"] * 50,
                                  ts_ms=np.repeat(np.arange(50) * 3000, 2), a=a, b=b,
                                  **{LAB: (a - b + (.1 + i / 4) * noise) / 1000}))
        path = cfg.parquet_path(date)
        path.parent.mkdir(parents=True)
        panel.drop("b").write_parquet(path)
        proto = panel_path(cfg, "b", date)
        proto.parent.mkdir(parents=True, exist_ok=True)
        panel.select("date", "instrument", "ts_ms", "b").reverse().write_parquet(proto)
    return cfg


@pytest.mark.parametrize("method,names", [("equal_z", ["a"]), ("ridge", ["b", "a"])])
def test_audit_lock_split_weights_and_reopen(cfg, method, names):
    ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    for _ in range(8):
        ledger.log("a", 15, {}, "screen", {})
    hc = HoldoutConfig(method=method, taus=(.05,), min_net_edge_bps=-100.)
    def audit(**kwargs):
        return evaluate_holdout(cfg, names, DATES[::-1], 15, holdout_cfg=hc, **kwargs)

    first = audit()
    assert first.eval_id == f"{'+'.join(sorted(names))}_h15_{method}"
    assert first.split["dev_dates"] == DATES[:4]
    assert first.split["embargo_dates"] == DATES[4:5]
    assert first.split["holdout_dates"] == DATES[-4:]
    assert first.holdout_stats["n_trials"] == 8
    assert first.holdout_stats["n_obs"] == 8
    assert first.holdout_stats["inst_sign_agreement"] == 1.
    assert first.checks["dsr_ok"] == (first.holdout_stats["dsr"] >= .95)
    assert first.passed == all(first.checks.values())
    assert [e["tau"] for e in first.edges_by_tau] == [.05, .01]
    saved = first.report_path.read_bytes()
    lock = explore_root(cfg) / "holdout_locks.jsonl"
    original = lock.read_bytes()
    with pytest.raises(HoldoutLockedError):
        audit()
    assert lock.read_bytes() == original

    for date in DATES[-4:]:
        path = cfg.parquet_path(date)
        pl.read_parquet(path).with_columns(-pl.col(LAB)).write_parquet(path)
    reopened = audit(force_unlock=True)
    assert reopened.forced_reopen and not reopened.passed and not reopened.checks["sign_ok"]
    assert reopened.weights == first.weights and reopened.dev_stats == first.dev_stats
    assert reopened.holdout_stats["mean_ic"] == pytest.approx(-first.holdout_stats["mean_ic"])
    assert reopened.holdout_stats["dsr"] == pytest.approx(first.holdout_stats["dsr"])
    assert reopened.report_path != first.report_path and first.report_path.read_bytes() == saved
    assert lock.read_bytes().startswith(original)
    assert [json.loads(s)["forced_reopen"] for s in lock.read_text().splitlines()] == [False, True]


def test_dsr_uses_daily_observations_and_pearson_kurtosis():
    arr = np.array([-.2, -.3, -.32, .02])
    series = pl.DataFrame(dict(date=np.repeat(np.arange(4), 2),
                               ic=np.repeat(arr, 2) + np.tile([-.01, .01], 4)))
    sr = arr.mean() / arr.std(ddof=1)
    z = (arr - arr.mean()) / arr.std()
    expected = deflated_sharpe_pvalue(abs(sr), 5, 4, -np.mean(z**3), np.mean(z**4))
    assert _dsr(series, 5) == pytest.approx(expected)
    assert _dsr(series.head(4), 5) == 1.


def test_weighted_ledger_reaches_holdout_dsr(cfg):
    first = evaluate_holdout(cfg, ["a"], DATES, 15)
    ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    ledger.log("prior", 15, {}, "search", {}, n_trials_weight=999.2)
    reopened = evaluate_holdout(cfg, ["a"], DATES, 15, force_unlock=True)
    assert reopened.holdout_stats["n_trials"] == 1000
    assert reopened.holdout_stats["dsr"] < first.holdout_stats["dsr"]


def test_competing_openers_get_one_report(cfg):
    def run(_):
        try:
            return evaluate_holdout(cfg, ["a"], DATES, 15).report_path
        except HoldoutLockedError:
            return None
    with ThreadPoolExecutor(2) as pool:
        assert sum(path is not None for path in pool.map(run, range(2))) == 1
    assert len((explore_root(cfg) / "holdout_locks.jsonl").read_text().splitlines()) == 1


def test_cli_and_dsr_gate(cfg, capsys, monkeypatch):
    monkeypatch.setattr("hft_autofactor.explore.cli.load_config", lambda _: cfg)
    args = ["holdout-eval", "--dates", ",".join(DATES), "--factors", "a", "--horizon", "15",
            "--min-dsr", "1", "--eval-id", "cli"]
    assert main(args) == 0
    output = capsys.readouterr().out
    for field in ("FAIL cli", "locked", "dev IC=", "holdout IC=", "DSR=", "best_net_bps"):
        assert field in output
    assert main(args) != 0
    assert "already locked" in capsys.readouterr().err


def test_only_dsr_gate_changes_at_threshold(cfg):
    hc = HoldoutConfig(min_retention=0., min_holdout_t=0., min_dsr=0., min_net_edge_bps=-100.)
    def audit(config, force=False):
        return evaluate_holdout(cfg, ["a"], DATES, 15, holdout_cfg=config, force_unlock=force)

    baseline = audit(hc)
    dsr = baseline.holdout_stats["dsr"]
    assert baseline.passed and 0 < dsr < 1
    assert audit(replace(hc, min_dsr=dsr), True).passed
    stricter = audit(replace(hc, min_dsr=float(np.nextafter(dsr, 1.))), True)
    assert not stricter.passed
    assert [name for name, passed in stricter.checks.items() if not passed] == ["dsr_ok"]


def test_invalid_split_or_label_leaves_holdout_available(cfg):
    with pytest.raises(ValueError):
        evaluate_holdout(cfg, ["a"], DATES, 15, holdout_cfg=replace(HoldoutConfig(), holdout_days=8))
    with pytest.raises(ValueError):
        evaluate_holdout(cfg, [LAB], DATES, 15)
    assert not (explore_root(cfg) / "holdout_locks.jsonl").exists()


def test_cs_gate_uses_half_spread_net_including_at_threshold(cfg):
    for date in DATES[-4:]:
        path = cfg.parquet_path(date)
        panel = pl.read_parquet(path).with_columns(pl.col(LAB) + .05)
        pl.concat([panel, panel.with_columns(pl.col("instrument") + "_copy")]).write_parquet(path)
    hc = HoldoutConfig(cs_top_k=2, edge_warmup_rows=5, min_net_edge_bps=100.)
    baseline = evaluate_holdout(cfg, ["a"], DATES, 15, holdout_cfg=hc)
    assert baseline.checks["net_edge_ok"]
    edge = baseline.cs_edge
    assert edge["n_rebalances"] == 4 * 9
    assert json.loads(baseline.report_path.read_text())["cs_edge"] == edge
    net = edge["half_spread_net_1x_bps"]
    assert net < hc.min_net_edge_bps
    for threshold, expected in [(hc.min_net_edge_bps, False), (net, True)]:
        gated = evaluate_holdout(cfg, ["a"], DATES, 15, force_unlock=True,
                                 holdout_cfg=replace(hc, use_cs_edge_gate=True, min_net_edge_bps=threshold))
        assert gated.checks == dict(baseline.checks, net_edge_ok=expected)


def test_scoring_failure_consumes_lock(cfg, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("injected scoring failure")

    monkeypatch.setattr("hft_autofactor.explore.holdout.non_overlapping_head_edge", fail)
    with pytest.raises(RuntimeError, match="injected scoring failure"):
        evaluate_holdout(cfg, ["a"], DATES, 15)
    with pytest.raises(HoldoutLockedError):
        evaluate_holdout(cfg, ["a"], DATES, 15)
