"""End-to-end blend evaluation on mixed base and explore partitions."""
import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from hft_autofactor.config import PipelineConfig
from hft_autofactor.eval.ic import spearman
from hft_autofactor.explore import BlendConfig, blend, evaluate_blend
from hft_autofactor.explore.cli import main
from hft_autofactor.explore.layout import panel_path
from hft_autofactor.explore.screen import cross_sectional_spread_edge, non_overlapping_head_edge


DATES = [f"202507{i:02}" for i in range(1, 9)]
LABEL = "fwd_mid_ret_15s"


@pytest.fixture
def cfg(tmp_path):
    cfg = PipelineConfig({}, tmp_path, tmp_path / "engine")
    rng = np.random.default_rng(77)
    # The embargo and holdout partitions deliberately do not exist.
    for date in DATES[:4] + DATES[5:7]:
        a, b, noise = rng.standard_normal((3, 64))
        base = pl.DataFrame({
            "date": [date] * 64, "instrument": np.repeat(["A", "B"], 32),
            "ts_ms": np.tile(np.arange(32) * 3000, 2), "a": a,
            LABEL: (a - 0.6 * b + 0.3 * noise) / 1000,
        })
        path = cfg.parquet_path(date)
        path.parent.mkdir(parents=True, exist_ok=True)
        base.write_parquet(path)
        path = panel_path(cfg, "b", date)
        path.parent.mkdir(parents=True, exist_ok=True)
        base.select("date", "instrument", "ts_ms", pl.Series("b", b)).reverse().write_parquet(path)
    return cfg


@pytest.mark.parametrize("method", ["ridge", "equal_z"])
def test_blend_causality_and_refits(cfg, method, monkeypatch):
    bc = BlendConfig(method=method, n_test_days=2, holdout_days=1)
    snapshots = []
    edge = blend.non_overlapping_head_edge

    def capture(panel, column, *args, **kwargs):
        snapshots.append(panel[column].to_numpy())
        return edge(panel, column, *args, **kwargs)

    monkeypatch.setattr(blend, "non_overlapping_head_edge", capture)

    def evaluate(names):
        return evaluate_blend(cfg, names, DATES[::-1], 15, blend_cfg=bc)

    report = evaluate(["a", "b"])
    assert report.dynamic_diagnostics == {}
    assert report.split == dict(train_dates=DATES[:4], test_dates=DATES[5:7],
                                holdout_dates=DATES[-1:], mode="anchored", embargo_days=1)
    train, test = [blend.load_multi_factor_panel(cfg, ["a", "b"], days)
                   for days in (DATES[:4], DATES[5:7])]
    raw = train.select("a", "b").to_numpy()
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    x = np.clip((raw - mean) / std, -5, 5)
    if method == "ridge":
        y = train[LABEL].to_numpy()
        w = np.linalg.solve(x.T @ x + 100 * np.eye(2), x.T @ ((y - y.mean()) / y.std()))
        w /= np.abs(w).sum()
    else:
        w = np.array([0.5, -0.5])
    np.testing.assert_allclose(list(report.weights.values()), w)
    expected = np.clip((test.select("a", "b").to_numpy() - mean) / std, -5, 5) @ w
    np.testing.assert_allclose(snapshots[0], expected)
    assert report.oos_stats["n_instruments"] == 2
    assert report.oos_stats["inst_sign_agreement"] == 1
    assert report.oos_stats["n_obs"] == 4
    labeled = test.with_columns(pl.Series("score", expected))
    lag_ics = []
    for session in labeled.sort("ts_ms").partition_by(["date", "instrument"]):
        lag_ics.append(spearman(session["score"][:-1], session[LABEL][1:]))
    assert report.oos_stats["lag1_oos_ic"] == pytest.approx(np.mean(lag_ics))
    assert report.oos_stats["lag1_retention"] == pytest.approx(
        max(0., np.mean(lag_ics) / report.oos_stats["mean_ic"]))
    assert [row["tau"] for row in report.edges_by_tau] == list(bc.taus)
    for row in report.edges_by_tau:
        assert row["direction"] == 1
        assert row["net_bps"] == pytest.approx(row["gross_bps"] - 6)
    for removed, remaining in [("a", "b"), ("b", "a")]:
        single = evaluate([remaining])
        assert not single.marginal_contributions
        other = single.oos_stats
        marginal = report.marginal_contributions[removed]
        assert marginal == pytest.approx(dict(
            without_oos_ic=other["mean_ic"], without_oos_icir=other["icir"],
            delta_abs_oos_ic=abs(report.oos_stats["mean_ic"]) - abs(other["mean_ic"]),
            delta_oos_icir=abs(report.oos_stats["icir"]) - abs(other["icir"]),
        ))
    for date in DATES[5:7]:
        path = cfg.parquet_path(date)
        pl.read_parquet(path).with_columns(-pl.col(LABEL)).write_parquet(path)
    changed = evaluate(["a", "b"])
    assert changed.weights == report.weights
    np.testing.assert_array_equal(snapshots[-1], snapshots[0])
    assert changed.oos_stats["mean_ic"] == pytest.approx(-report.oos_stats["mean_ic"])
    assert changed.edges_by_tau[0]["direction"] == 1


def test_missing_and_clipping():
    train = pl.DataFrame({"a": [1., 3., np.inf], "b": [None, -2., 2.]})
    test = pl.DataFrame({"a": [100., None, np.nan], "b": [None, -100., np.inf],
                         "instrument": ["A"] * 3, "date": ["D"] * 3,
                         "ts_ms": [0, 1, 2], LABEL: [0.] * 3})
    _, matrix = blend._standardize(train, test, ["a", "b"], 2.)
    scored = blend._scored(test, matrix, np.array([0.5, -0.5]), LABEL)
    np.testing.assert_equal(scored["blend_score"].to_numpy(), [1., 1., np.nan])


def test_head_warmup_counts_prior_finite_signals_per_session():
    rows = [(day, instrument, ts, score, ret) for day in ["D1", "D2"] for instrument in ["A", "B"]
            for ts, score, ret in [(0, 2., 0.1), (3000, np.nan, 0.1), (6000, 1., None),
                                   (9000, 3., .001)]]
    panel = pl.DataFrame(rows, schema=["date", "instrument", "ts_ms", "score", LABEL], orient="row")
    def edge(warmup):
        return non_overlapping_head_edge(panel, "score", 15, direction=1, warmup_rows=warmup)

    assert edge(0)["n_trades"] == 8
    warmed = edge(2)
    assert warmed["long_n_trades"] == 4 and warmed["short_n_trades"] == 0
    assert warmed["gross_bps"] == pytest.approx(10.)
    assert edge(3)["n_trades"] == 0


def test_cs_schedule_market_neutrality_and_daily_sharpe():
    rows = []
    for day, multiplier in [("D1", 1), ("D2", -2)]:
        for ts in ([0, 3000, 6000, 9000, 21000] if day == "D1" else [0, 3000, 6000, 9000]):
            for instrument, ret in zip("ABCD", [4, 2, 1, -1]):
                # Tied scores rank alphabetically. Only 3 ETFs have labels at 3000.
                bps = ret * multiplier if ts in (6000, 21000) else ret * 100
                label = np.nan if ts == 3000 and instrument == "A" else bps / 1e4
                rows.append((day, instrument, ts, 1., label))
    panel = pl.DataFrame(rows[::-1], schema=["date", "instrument", "ts_ms", "score", LABEL], orient="row")
    def evaluate(frame):
        return cross_sectional_spread_edge(frame, "score", 15, direction=1, top_k=2,
                                           warmup_rows=1, cost_bps_per_side=.25)

    edge = evaluate(panel)
    assert edge["n_rebalances"] == 3 and edge["n_days"] == 2
    assert edge["spread_gross_bps"] == pytest.approx(0.)
    assert edge["spread_net_2x_bps"] == pytest.approx(-1.)
    assert edge["half_spread_net_1x_bps"] == pytest.approx(-.5)
    assert edge["hit_rate"] == pytest.approx(2 / 3)
    daily = np.array([2., -3.5])
    assert edge["daily_spread_sharpe"] == pytest.approx(np.sqrt(242) * daily.mean() / daily.std(ddof=1))
    shifted = evaluate(panel.with_columns((pl.col(LABEL) + .05 * (pl.col("date") == "D1")).alias(LABEL)))
    for metric in ("spread_gross_bps", "long_excess_gross_bps"):
        assert shifted[metric] == pytest.approx(edge[metric], rel=0, abs=1e-9)


def test_degenerate_and_missing_factor(cfg):
    with pytest.raises(FileNotFoundError, match="unknown"):
        blend.load_multi_factor_panel(cfg, ["unknown"], DATES[:1])
    for date in DATES[:4] + DATES[5:7]:
        path = cfg.parquet_path(date)
        pl.read_parquet(path).with_columns(pl.lit(1.).alias("constant")).write_parquet(path)
    report = evaluate_blend(cfg, ["constant"], DATES, 15,
                            blend_cfg=BlendConfig(n_test_days=2, holdout_days=1))
    assert report.weights == {"constant": 0.}
    payload = json.loads(report.report_path.read_text())
    assert payload["oos_stats"]["mean_ic"] is None
    assert payload["edges_by_tau"][0]["n_trades"] == 0


def test_cli(cfg, capsys, monkeypatch):
    monkeypatch.setattr("hft_autofactor.explore.cli.load_config", lambda _: cfg)
    assert main(["blend", "--dates", "20250701..20250708", "--factors", "a,b",
                 "--horizon", "15", "--method", "equal_z", "--n-test-days", "2",
                 "--holdout-days", "1", "--taus", "0.01,0.02", "--cost-bps-per-side", "2"]) == 0
    summary = capsys.readouterr().out
    for field in ("weights", "OOS IC=", "t(NW)", "lag-1 retention=", "instrument sign agreement",
                  "tau=2.00%", "delta ICIR=", "blend_h15_20250701_20250708"):
        assert field in summary


@pytest.fixture
def regime(tmp_path):
    cfg = PipelineConfig({}, tmp_path, tmp_path / "engine")
    days = [f"202509{i:02}" for i in range(1, 19)]
    rng = np.random.default_rng(837)
    for i, day in enumerate(days):
        a, b, noise = rng.standard_normal((3, 192))
        early = np.clip((12 - i) / 2, 0, 1)
        ret = (early * a + (1 - early) * b + .25 * noise) / 1000
        panel = pl.DataFrame(dict(date=day, instrument=np.repeat(["A", "B"], 96),
                                  ts_ms=np.tile(np.arange(96) * 3000, 2), a=a, b=b))
        path = cfg.parquet_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.with_columns(pl.Series(LABEL, ret)).write_parquet(path)
    bc = BlendConfig(method="dynamic_ridge", n_test_days=7, dyn_window_days=2,
                     dyn_ema_gamma=1., taus=(.05,))
    return cfg, days, bc


def test_dynamic_causality(regime, monkeypatch):
    cfg, days, bc = regime
    snapshots = []
    edge = blend.non_overlapping_head_edge

    def capture(panel, *args, **kwargs):
        snapshots.append(panel)
        return edge(panel, *args, **kwargs)

    monkeypatch.setattr(blend, "non_overlapping_head_edge", capture)

    def evaluate():
        return evaluate_blend(cfg, ["a", "b"], days, 15, blend_cfg=bc)

    baseline = evaluate()
    day = days[-3]
    windows = baseline.dynamic_diagnostics["window_dates_by_day"]
    for d, window in windows.items():
        i = days.index(d)
        assert window == days[i-3:i-1]
    path = cfg.parquet_path(day)
    pl.read_parquet(path).with_columns(-pl.col(LABEL)).write_parquet(path)
    labels_changed = evaluate()
    for d in days[-3:]:
        path = cfg.parquet_path(d)
        pl.read_parquet(path).with_columns(-pl.col("a"), pl.col("b") * 177,
                                           pl.col(LABEL) + pl.col("a")).write_parquet(path)
    future_changed = evaluate()
    for i, report in enumerate([labels_changed, future_changed], start=1):
        assert report.is_stats == baseline.is_stats
        assert report.dynamic_diagnostics["per_day_weights"][day] == baseline.dynamic_diagnostics["per_day_weights"][day]
        cutoff = pl.col("date") <= day if i == 1 else pl.col("date") < day
        def score_bytes(panel):
            return panel.filter(cutoff)["blend_score"].to_numpy().tobytes()
        assert score_bytes(snapshots[i]) == score_bytes(snapshots[0])


def test_dynamic_regime_and_marginals(regime):
    cfg, days, bc = regime
    report = evaluate_blend(cfg, ["a", "b"], days, 15, blend_cfg=bc)
    static = evaluate_blend(cfg, ["a", "b"], days, 15, blend_cfg=replace(bc, method="ridge"))
    daily = report.dynamic_diagnostics["per_day_weights"]
    assert daily[days[-7]]["a"] > .8
    assert daily[days[-1]]["b"] > .8
    assert report.oos_stats["mean_ic"] > static.oos_stats["mean_ic"] + .2
    for name, other in [("a", "b"), ("b", "a")]:
        assert report.weights[name] == pytest.approx(np.mean([w[name] for w in daily.values()]))
        single = evaluate_blend(cfg, [other], days, 15, blend_cfg=bc)
        assert report.marginal_contributions[name]["without_oos_ic"] == pytest.approx(single.oos_stats["mean_ic"])


def test_dynamic_invariance_to_scale_and_row_count(regime):
    cfg, days, bc = regime
    def daily_weights():
        report = evaluate_blend(cfg, ["a", "b"], days, 15, blend_cfg=bc)
        return np.array([list(w.values()) for w in report.dynamic_diagnostics["per_day_weights"].values()])

    before = daily_weights()
    for day in days:
        path = cfg.parquet_path(day)
        panel = pl.read_parquet(path).with_columns(pl.col("a") * 100, pl.col("b") / 8)
        duplicate = panel.with_columns(pl.col("ts_ms") + 1)
        pl.concat([panel, duplicate]).write_parquet(path)
    np.testing.assert_allclose(daily_weights(), before, rtol=1e-12, atol=1e-14)


def test_dynamic_filtering_and_smoothing(regime):
    cfg, days, bc = regime
    bc = replace(bc, dyn_top_k=1, dyn_min_icir=.5)
    def diagnostics(config):
        return evaluate_blend(cfg, ["a", "b"], days, 15, blend_cfg=config).dynamic_diagnostics

    raw = diagnostics(bc)
    smooth = diagnostics(replace(bc, dyn_ema_gamma=.2))
    assert raw["mean_active_factors"] == smooth["mean_active_factors"] == 1.
    assert smooth["mean_daily_weight_l1_turnover"] < raw["mean_daily_weight_l1_turnover"]
    previous = None
    for day, row in raw["per_day_weights"].items():
        weights = np.array(list(row.values()))
        assert np.count_nonzero(weights) == 1
        if previous is not None:
            weights = .8 * previous + .2 * weights
            weights /= np.abs(weights).sum()
        np.testing.assert_allclose(list(smooth["per_day_weights"][day].values()), weights)
        previous = weights

    # A high threshold keeps only reliably positive ICs early in the regime.
    filtered = diagnostics(replace(bc, dyn_top_k=None, dyn_min_icir=5))
    assert filtered["per_day_weights"][days[-7]] == {"a": 1., "b": 0.}


def test_dynamic_duplicate_factors_and_return_outliers(cfg):
    a, b = (v.ravel() for v in np.indices((9, 9)))
    factors = ["a1", "a2", "b"]
    for day in DATES[:4] + DATES[5:7]:
        panel = pl.DataFrame(dict(date=day, instrument="A", ts_ms=np.arange(a.size) * 3000,
                                  a1=a, a2=a, b=b)).with_columns(pl.Series(LABEL, (a + b) * .001))
        panel.write_parquet(cfg.parquet_path(day))
    bc = BlendConfig(method="dynamic_ridge", n_test_days=2, holdout_days=1, dyn_shrinkage=.1)
    def evaluate(config):
        return evaluate_blend(cfg, factors, DATES, 15, blend_cfg=config)

    weights = evaluate(bc).weights
    assert weights["a1"] == pytest.approx(weights["a2"])
    assert (weights["a1"] + weights["a2"]) / weights["b"] == pytest.approx(2 / 1.9)
    equal = evaluate(replace(bc, method="equal_z")).weights
    assert (equal["a1"] + equal["a2"]) / equal["b"] == pytest.approx(2.)
    # An extreme tail return keeps its rank and must leave the fit identical.
    path = cfg.parquet_path(DATES[2])
    pl.read_parquet(path).with_columns(
        pl.when(pl.col(LABEL) == pl.col(LABEL).max()).then(1e6).otherwise(pl.col(LABEL)).alias(LABEL)
    ).write_parquet(path)
    assert evaluate(bc).weights == weights


def test_dynamic_missing_embargo_and_no_finite_ic(cfg):
    # Base file exists for the embargo, but the b partition is missing.
    cfg.parquet_path(DATES[4]).parent.mkdir(parents=True, exist_ok=True)
    pl.read_parquet(cfg.parquet_path(DATES[0])).with_columns(
        pl.lit(DATES[4]).alias("date")).write_parquet(cfg.parquet_path(DATES[4]))
    for d in DATES[:4] + DATES[5:7]:
        path = cfg.parquet_path(d)
        pl.read_parquet(path).with_columns(pl.lit(0.).alias(LABEL)).write_parquet(path)
    bc = BlendConfig(method="dynamic_ridge", n_test_days=2, holdout_days=1, dyn_window_days=1)
    report = evaluate_blend(cfg, ["a", "b"], DATES, 15, blend_cfg=bc)
    assert report.dynamic_diagnostics["window_dates_by_day"] == {DATES[5]: DATES[3:4], DATES[6]: DATES[:4]}
    assert report.weights == {"a": 0., "b": 0.}
    assert json.loads(report.report_path.read_text())["oos_stats"]["mean_ic"] is None


@pytest.mark.parametrize(("key", "value"), [
    ("dyn_window_days", 0), ("dyn_window_days", 1.5), ("dyn_top_k", -1),
    ("dyn_ema_gamma", np.nan), ("dyn_ema_gamma", 0.), ("dyn_ema_gamma", 1.1),
    ("dyn_shrinkage", 0.), ("dyn_shrinkage", np.inf), ("dyn_shrinkage", 1.01),
    ("dyn_max_weight", 0.), ("dyn_max_weight", 1.01), ("dyn_max_weight", True),
    ("dyn_min_icir", -.1), ("dyn_min_icir", np.nan), ("dyn_shrinkage", None),
])
def test_dynamic_validation(key, value):
    with pytest.raises(ValueError, match=key):
        evaluate_blend(None, ["a"], DATES, 15, blend_cfg=BlendConfig(**{key: value}))


def test_dynamic_coverage_weighting_and_weight_cap(cfg):
    rng = np.random.default_rng(123)
    for day in DATES[:4] + DATES[5:7]:
        a, b, c, noise = rng.standard_normal((4, 128))
        inst = np.repeat(["A", "B", "C", "D"], 32)
        sparse = np.where(inst == "A", a, np.nan)
        panel = pl.DataFrame(dict(
            date=day, instrument=inst, ts_ms=np.tile(np.arange(32) * 3000, 4),
            full_a=a, sparse_a=sparse, full_b=b, full_c=c,
            **{LABEL: (a + 0.5 * b + 0.5 * c + 0.2 * noise) / 1000},
        ))
        panel.write_parquet(cfg.parquet_path(day))
    bc = BlendConfig(method="dynamic_ridge", n_test_days=2, holdout_days=1, dyn_shrinkage=1.0)
    rep = evaluate_blend(cfg, ["full_a", "sparse_a", "full_b", "full_c"], DATES, 15, blend_cfg=bc)
    assert abs(rep.weights["sparse_a"]) < 0.5 * abs(rep.weights["full_a"])
    capped = evaluate_blend(cfg, ["full_a", "sparse_a", "full_b", "full_c"], DATES, 15,
                            blend_cfg=replace(bc, dyn_max_weight=0.30))
    for row in capped.dynamic_diagnostics["per_day_weights"].values():
        assert max(abs(v) for v in row.values()) <= 0.30 + 1e-9
        assert sum(abs(v) for v in row.values()) == pytest.approx(1.0)


def test_dynamic_cli(cfg, monkeypatch, capsys):
    monkeypatch.setattr("hft_autofactor.explore.cli.load_config", lambda _: cfg)
    assert main(["blend", "--dates", "20250701..20250708", "--factors", "a,b",
                 "--horizon", "15", "--method", "dynamic_ridge", "--n-test-days", "2",
                 "--holdout-days", "1", "--dyn-window-days", "2", "--dyn-top-k", "1",
                 "--dyn-min-icir", ".01", "--dyn-shrinkage", "1", "--dyn-ema-gamma", ".2"]) == 0
    assert "dynamic avg_active=1.00 mean_l1_turnover=" in capsys.readouterr().out
