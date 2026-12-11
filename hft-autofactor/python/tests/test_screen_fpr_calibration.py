from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hft_autofactor.eval.gating import TrialLedger, t_hurdle
from hft_autofactor.eval.ic import ic_stats, label_column, spearman
from hft_autofactor.explore import DevTestAuditLog, Prototype, ScreenConfig, calibrate_screen_fpr, screen
from hft_autofactor.explore.cli import _gate_settings, build_parser
from hft_autofactor.explore.fpr_calibration import _LabelBlocks


PROFILES = Path(__file__).resolve().parents[2] / "config/gating_v3.yaml"
DATES = [f"202601{day:02d}" for day in range(1, 13)]
HORIZONS = (15, 30, 60, 300, 900)
LOOSE = ScreenConfig(n_test_days=6, min_abs_ic=0, min_retention=0, min_is_t=0, use_hl_hurdle=False)


def shock_panel(seed, instruments=15):
    rng = np.random.default_rng(seed)
    frames = []
    for date in DATES:
        factor, market = rng.normal(size=(2, 32))
        frames.append(pl.DataFrame(dict(date=date, ts_ms=np.arange(32) * 3000, factor=factor,
                                        fwd_mid_ret_15s=market * .001)).join(
            pl.DataFrame({"instrument": [str(index) for index in range(instruments)]}), how="cross"))
    return pl.concat(frames)


@pytest.fixture
def run_screen(small_cfg, monkeypatch):
    proto = Prototype("factor", "mechanism", "info", "idea", lambda part: part["factor"], "test")

    def run(panel, cfg, horizons=(15,), **kwargs):
        monkeypatch.setattr(screen, "load_explore_panel", lambda *args: panel)
        return screen.screen_prototype(small_cfg, proto, DATES, horizons=horizons, screen_cfg=cfg,
                                       library_factors=[], **kwargs)
    return run


def test_common_shock_pooled_vs_daily(run_screen):
    panel = shock_panel(4)
    daily = [spearman(day["factor"], day["fwd_mid_ret_15s"]) for day in
             panel.filter((pl.col("instrument") == "0") & pl.col("date").is_in(DATES[-6:])).partition_by("date")]
    expected = ic_stats(pl.DataFrame({"ic": daily}), "factor", 15, max_lag=2)
    pooled = run_screen(panel, LOOSE)
    clustered = run_screen(panel, replace(LOOSE, cluster_t_by_date=True))
    row, = clustered.horizons
    assert row["oos_n_obs"] == 90 and expected.n_obs == 6
    assert row["oos_t_stat_daily_nw"] == pytest.approx(expected.t_stat_nw)
    assert abs(row["oos_t_stat_nw"]) > 2 > abs(expected.t_stat_nw)
    assert pooled.passed and not clustered.passed and not row["oos_t_ok"]


def test_repeated_touch_hurdle(run_screen, tmp_path):
    panel = shock_panel(0)
    cfg = replace(LOOSE, cluster_t_by_date=True)
    assert run_screen(panel, cfg).passed
    audit = DevTestAuditLog(tmp_path / "touches.jsonl")
    audit.log_retroactive_estimate("history", identifier="old", horizon_s=15, val_dates=DATES[-6:],
                                   n_touches_estimated=50)
    report = run_screen(panel, replace(cfg, use_dev_audit_oos_hurdle=True), dev_audit=audit)
    row, = report.horizons
    assert row["dev_test_split_touches"] == 51
    assert row["effective_oos_t_hurdle"] == t_hurdle(51)
    assert cfg.min_oos_t < abs(row["oos_t_stat_daily_nw"]) < row["effective_oos_t_hurdle"]
    assert not row["oos_t_ok"] and not report.passed


def test_fee_tiers(run_screen):
    panel = shock_panel(0, 2).with_columns((32 - pl.col("ts_ms") / 1500).alias("factor"))
    panel = panel.with_columns((pl.col("factor").sign() * .00035).alias(label_column(15)))
    cfg = replace(LOOSE, min_oos_t=0, min_net_edge_bps=0, cost_bps_per_side=.9)
    assert run_screen(panel, cfg).passed
    report = run_screen(panel, replace(cfg, cost_scenarios_bps_per_side=(.9, 1.4, 2.9)))
    row, = report.horizons
    assert row["scenario_net_edges_bps"] == pytest.approx({"0.9bp": 1.7, "1.4bp": .7, "2.9bp": -2.3})
    assert not row["net_edge_ok"] and not report.passed


def test_horizon_multiplicity(run_screen, tmp_path):
    panel = shock_panel(0, 2).with_columns(pl.col(label_column(15)).alias(label_column(h)) for h in HORIZONS[1:])
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.log("old", 15, {}, "test", {}, n_trials_weight=100)
    report = run_screen(panel, replace(LOOSE, use_hl_hurdle=True, adjust_horizon_multiplicity=True),
                        HORIZONS, ledger=ledger)
    for count, row in enumerate(report.horizons, 101):
        assert row["effective_is_t_hurdle"] == t_hurdle(count * 5) > t_hurdle(count)


@pytest.mark.parametrize("scheme", ["day_derangement", "circular_rademacher"])
def test_calibration(scheme):
    cfg = replace(ScreenConfig.from_yaml(PROFILES, "v4_calibrated"), n_test_days=6)
    panel = shock_panel(4, 5).with_columns(
        pl.col(label_column(15)).rolling_mean(2).over("date", "instrument").alias(label_column(30)))
    result = calibrate_screen_fpr(panel, "factor", DATES, screen_cfg=cfg, n_perms=60, scheme=scheme,
                                  dev_touches_seed=100)
    assert result["passed_calibration"] is True and result["cluster_t_by_date"] is True
    assert result["empirical_fpr"] == result["n_false_positives"] / 60 <= .05
    assert 0 < result["single_test_oos_t_ge_2_rate"] < 1
    assert result["effective_is_t_hurdle"] == result["effective_oos_t_hurdle"] == t_hurdle(200)


def test_calibrator_can_fail_and_fees_can_veto():
    panel = shock_panel(0, 2).with_columns(pl.col("ts_ms").alias("factor"))
    panel = panel.with_columns((pl.col("factor") * 1e-8).alias(label_column(15)))
    cfg = replace(LOOSE, min_oos_t=0)
    def run(config):
        return calibrate_screen_fpr(panel, "factor", DATES, screen_cfg=config, n_perms=2)
    assert run(cfg)["passed_calibration"] is False
    assert run(replace(cfg, min_net_edge_bps=0, cost_scenarios_bps_per_side=(100,)))["empirical_fpr"] == 0


@pytest.mark.parametrize("scheme", ["day_derangement", "circular_rademacher"])
def test_permutations_keep_common_market_clock(scheme):
    dates = DATES[:3]
    rows = [(date, str(inst), day * 86_400_000 + tick * 3000, 1000 + day * 100 + inst * 10 + tick)
            for day, date in enumerate(dates) for inst in range(2) for tick in range(6)
            if (day, inst, tick) != (1, 1, 3)]
    panel = pl.DataFrame(rows, schema=["date", "instrument", "ts_ms", "label"], orient="row").reverse()
    blocks = _LabelBlocks(panel.with_columns((pl.col("label") * 2).alias("other")), dates, ["label", "other"])
    result = blocks.draw(np.random.default_rng(42), scheme)
    np.testing.assert_allclose(result["label"].to_numpy() * 2, result["other"].to_numpy())
    for date, part in result.partition_by("date", as_dict=True).items():
        day = dates.index(date[0])
        complete = part.filter(pl.col("instrument") == "0")
        signed = complete["label"].to_numpy()
        assert len(set(np.sign(signed))) == 1
        decoded = np.abs(signed).astype(int) - 1000
        donors = set(decoded // 100)
        shifts = set((decoded % 10 - complete["ts_ms"].to_numpy() % 86_400_000 // 3000) % 6)
        assert len(donors) == len(shifts) == 1
        donor, shift = donors.pop(), shifts.pop()
        if scheme == "day_derangement":
            assert donor != day and shift == 0
        else:
            assert donor == day and shift != 0
        for _, inst, ts, value, _ in part.iter_rows():
            tick = (ts % 86_400_000 // 3000 + shift) % 6
            if (donor, int(inst), tick) == (1, 1, 3):
                assert np.isnan(value)
            else:
                assert value == np.sign(signed[0]) * (1000 + donor * 100 + int(inst) * 10 + tick)


@pytest.mark.parametrize("profile", ["v2_compat", "v3_taker", "v3_maker", "v4_calibrated"])
def test_profiles_round_trip(profile):
    cfg = ScreenConfig.from_yaml(PROFILES, profile)
    strict = profile != "v2_compat"
    names = ("cluster_t_by_date", "use_dev_audit_oos_hurdle", "adjust_horizon_multiplicity")
    assert all(getattr(cfg, name) is strict for name in names)
    assert cfg.cost_scenarios_bps_per_side == ((.9, 1.4, 2.9) if strict else ())
    parse = build_parser().parse_args
    base = ["screen", "--dates", DATES[0]]
    overrides = [("--no-" if strict else "--") + name.replace("_", "-") for name in names]
    changed, flags = _gate_settings(parse([*base, "--gate-config", str(PROFILES), "--profile", profile, *overrides]))
    assert changed == replace(cfg, **dict.fromkeys(names, not strict)) == _gate_settings(parse(base + flags))[0]
