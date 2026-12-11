import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hft_autofactor.eval.ic import spearman
from hft_autofactor.explore import screen
from hft_autofactor.explore.cli import _gate_settings, build_parser
from hft_autofactor.explore.complexity import audit_spec_complexity, series_quality_metrics
from hft_autofactor.explore.registry import Prototype
from hft_autofactor.explore.screen import ScreenConfig, orthogonal_residual_ic, screen_prototype


PROFILES = Path(__file__).resolve().parents[2] / "config/gating_v3.yaml"


def test_ast_scopes_reassignment_and_concentration(tmp_path):
    path = tmp_path / "factor.py"
    path.write_text("""def compute(part):
    z = _z(pl.col("rv_300s"), 20)
    a = z.sign() + part["trade_gap_ms"].sign()
    z = pl.col("oir")
    return z.sign() + a + pl.col("wdi")
""")
    assert audit_spec_complexity(path, max_cols=3) == dict(
        cols=["oir", "rv_300s", "trade_gap_ms", "wdi"], n_cols=4, max_cols=3, cols_ok=False,
        bad_sign_cols=["rv_300s", "trade_gap_ms"], passed=False)
    assert audit_spec_complexity('x = pl.col("rv_60s")\nx = part["oir"]\nx.sign()')["passed"]
    panel = pl.DataFrame({"x": [0.] * 99 + [100., None, float("inf")]})
    quality = series_quality_metrics(panel, "x")
    assert quality["finite_frac"] == pytest.approx(100 / 102)
    assert quality["active_frac"] == pytest.approx(.01)
    assert quality["top1_var_share"] == pytest.approx(.99)


@pytest.mark.parametrize("cmd,required", [("screen", ["--dates", "20260901"]),
                                          ("round", ["--round", "iter003_round1", "--spec-dir", "."])])
def test_profile_overrides(cmd, required):
    parse = build_parser().parse_args
    assert _gate_settings(parse([cmd] + required))[0] == ScreenConfig.from_yaml(PROFILES, "v2_compat")
    cfg, flags = _gate_settings(parse([cmd, *required, "--gate-config", str(PROFILES),
                                       "--profile", "v3_maker", "--min-abs-ic", ".04",
                                       "--no-hl-hurdle", "--holdout-days", "0"]))
    assert (cfg.min_abs_ic, cfg.min_net_edge_bps, cfg.use_hl_hurdle) == (.04, 1., False)
    assert _gate_settings(parse(["screen", "--dates", "20260901", *flags]))[0] == cfg
    assert ScreenConfig.from_yaml(PROFILES).min_net_edge_bps == 2.


def test_residual_uses_is_coefficients_and_complete_pairs():
    rng = np.random.default_rng(8)
    panels = []
    for coefficient in (3., -4.):
        b, noise = rng.normal(size=(2, 120))
        f = coefficient * b + noise
        panels.append(pl.DataFrame(dict(date=["d"] * len(f), instrument=["i"] * len(f),
                                        x=f, b=b, empty=[None] * len(f), fwd_mid_ret_15s=noise)))
    a, b = panels
    a = a.with_columns(pl.when(pl.int_range(pl.len()) < 5).then(float("nan"))
                       .otherwise(pl.col("b")).alias("b"))
    stats = orthogonal_residual_ic(a, b, "x", 15, basis_factors=["b", "x", "empty", "absent"],
                                   is_lag=1, oos_lag=1)
    x = a["b"].to_numpy()[5:]
    slope, intercept = np.polyfit(x, a["x"].to_numpy()[5:], 1)
    expected = b["x"].to_numpy() - slope * b["b"].to_numpy() - intercept
    assert stats["basis_used"] == ["b"]
    assert stats["oos_mean_ic"] == pytest.approx(spearman(expected, b["fwd_mid_ret_15s"].to_numpy()))
    assert stats["is_mean_ic"] > .98 and stats["r2_is"] > .80


def test_screen_gates_record_and_reject(small_cfg, monkeypatch, tmp_path):
    rng = np.random.default_rng(42)
    dates = [f"202609{d:02d}" for d in range(1, 13)]
    frames = []
    for date in dates:
        for inst in ("1", "2", "3"):
            x = rng.normal(size=80)
            direction = -1 if inst == "3" and date in dates[-3:] else 1
            frames.append(pl.DataFrame(dict(date=date, instrument=inst, ts_ms=np.arange(80) * 3000,
                                            factor=x, oir=x, fwd_mid_ret_15s=direction * x + rng.normal(0, .2, 80))))
    panel = pl.concat(frames).reverse()
    monkeypatch.setattr(screen, "load_explore_panel", lambda *args: panel)
    spec = tmp_path / "factor.py"
    spec.write_text('def compute(part):\n    return part["oir"]\n')
    proto = Prototype("factor", "mechanism", "info", "idea", lambda part: part["oir"], str(spec))
    config = ScreenConfig(n_test_days=3, min_is_t=0, min_oos_t=0, min_abs_ic=0,
                          min_retention=0, use_hl_hurdle=False, max_spec_cols=4)
    def run():
        return screen_prototype(small_cfg, proto, dates, horizons=[15],
                                screen_cfg=config, library_factors=[])
    assert run().passed
    config.max_top1_var_share = .001
    config.min_lag1_retention = .9
    config.min_inst_sign_agreement = .8
    config.min_resid_ic = .01
    report = run()
    assert not report.passed and any("top1_var_share" in s for s in report.reasons)
    row = report.horizons[0]
    assert row["n_instruments"] == 3 and row["inst_sign_agreement"] == pytest.approx(2 / 3)
    assert not row["lag1_ok"] and not row["inst_consistency_ok"] and not row["resid_ok"]
    assert row["resid_stats"]["r2_is"] == pytest.approx(1.)
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert payload["quality"]["complexity"]["passed"]
    assert payload["screen_config"]["min_lag1_retention"] == .9
