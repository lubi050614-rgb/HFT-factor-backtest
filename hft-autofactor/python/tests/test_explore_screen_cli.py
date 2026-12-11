"""Explore-lane pre-screen and hftaf-explore CLI tests.

Synthetic partitions are written directly under ``cfg.parquet_path`` with a
planted signal: ``last_px`` carries a fresh N(0,1) signal each row and every
label equals signal + small noise, so an identity prototype on ``last_px``
has RankIC ~ 1 at every horizon while library factors (pure noise) have
near-zero correlation with it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hft_autofactor.config import PipelineConfig
from hft_autofactor.eval.gating import TrialLedger, t_hurdle
from hft_autofactor.explore.cli import build_parser, main as explore_main
from hft_autofactor.explore.layout import panel_path, spec_meta_path, spec_path
from hft_autofactor.explore.registry import explore_prototype
from hft_autofactor.explore.runner import run_prototype
from hft_autofactor.explore.screen import (
    PANEL_FACTORS,
    ScreenConfig,
    active_library_correlations,
    head_long_short_stats,
    library_correlations,
    non_overlapping_head_edge,
    screen_prototype,
)
from hft_autofactor.ingest import DEFAULT_FACTORS

DATES = [f"202506{d:02d}" for d in range(2, 14)]  # 12 synthetic days
INSTRUMENTS = ("510300", "510050", "159915", "588000")
N_ROWS = 80
START_MS = 34_200_000
HORIZONS = (15, 30, 60, 300, 900)


# --------------------------------------------------------------------- #
# synthetic partition builder                                           #
# --------------------------------------------------------------------- #
def write_synthetic_partitions(
    cfg: PipelineConfig, dates=DATES, *, seed: int = 5, label_noise: float = 0.25
) -> None:
    rng = np.random.default_rng(seed)
    for date in dates:
        records = []
        for inst in INSTRUMENTS:
            mid = 4.0
            for r in range(N_ROWS):
                signal = rng.standard_normal()
                mid += rng.normal(0.0, 0.0005)
                ts = START_MS + r * 3000
                rec = {
                    "date": date,
                    "exchange": "sse",
                    "instrument": inst,
                    "ts_ms": ts,
                    "snap_seq": 1000 + r,
                    "flags": 0,
                    "mid_px": mid,
                    "last_px": signal,  # planted signal column
                    "bid1_px": mid - 0.001,
                    "ask1_px": mid + 0.001,
                    "bid1_qty": 10000,
                    "ask1_qty": 8000,
                    "depth_bid5": 50000,
                    "depth_ask5": 42000,
                    "oir": rng.standard_normal(),
                    "wdi": rng.standard_normal(),
                    "quoted_spread_ticks": 2.0,
                    # opt-in wishlist engine columns (noise doubles here; on
                    # the real panel these are the materialized trade-size /
                    # arrival factors -- kept so PANEL_FACTORS dedup sees a
                    # realistic extended universe)
                    "avg_trade_size_60s": 1.0 + abs(rng.standard_normal()),
                    "n_trades_60s": float(rng.integers(0, 200)),
                    "large_trade_share_60s": rng.uniform(0.0, 1.0),
                    "trade_gap_ms": float(rng.integers(0, 3000)),
                    "cum_trade_vol": float(rng.integers(100, 10_000_000)),
                    "channel": 1,
                }
                for h in HORIZONS:
                    rec[f"fwd_mid_ret_{h}s"] = signal + label_noise * rng.standard_normal()
                    rec[f"fwd_last_ret_{h}s"] = signal + label_noise * rng.standard_normal()
                records.append(rec)
        path = cfg.parquet_path(date)
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(records).write_parquet(path)


def signal_proto():
    return explore_prototype(
        name="planted_signal_f",
        mechanism="reads the planted signal column (test double)",
        info_set="last_px",
        inspiration="synthetic fixture",
        compute=lambda part: part["last_px"],
    )


def duplicate_proto():
    return explore_prototype(
        name="oir_copy_f",
        mechanism="exact copy of the library oir (must be flagged duplicate)",
        info_set="oir",
        inspiration="synthetic fixture",
        compute=lambda part: part["oir"],
    )


def weak_proto():
    return explore_prototype(
        name="mid_drift_f",
        mechanism="signed mid drift (uncorrelated with the planted labels)",
        info_set="mid_px",
        inspiration="synthetic fixture",
        compute=lambda part: part["mid_px"].log().diff(1),
    )


def wishlist_duplicate_proto():
    return explore_prototype(
        name="lts_copy_f",
        mechanism=(
            "exact copy of the materialized wishlist column "
            "large_trade_share_60s; only caught when dedup covers the panel"
        ),
        info_set="large_trade_share_60s",
        inspiration="synthetic fixture",
        compute=lambda part: part["large_trade_share_60s"],
    )


@pytest.fixture
def explore_cfg(small_cfg):
    write_synthetic_partitions(small_cfg)
    return small_cfg


def _run(cfg, proto):
    result = run_prototype(cfg, proto, DATES, chunk_days=4, k=3)
    assert result.status == "ok", result.message
    return result


# --------------------------------------------------------------------- #
# library correlations                                                  #
# --------------------------------------------------------------------- #
def test_library_correlations_detect_identity_duplicate(explore_cfg):
    _run(explore_cfg, duplicate_proto())
    from hft_autofactor.explore.runner import load_explore_panel

    panel = load_explore_panel(explore_cfg, "oir_copy_f", DATES)
    corrs = library_correlations(panel, "oir_copy_f", max_obs=50_000)
    assert corrs["oir"] == pytest.approx(1.0, abs=1e-12)
    assert abs(corrs["wdi"]) < 0.1
    assert "planted_signal_f" not in corrs  # only DEFAULT_FACTORS are scored


def test_library_correlations_subsample_is_deterministic(explore_cfg):
    _run(explore_cfg, signal_proto())
    from hft_autofactor.explore.runner import load_explore_panel

    panel = load_explore_panel(explore_cfg, "planted_signal_f", DATES)
    a = library_correlations(panel, "planted_signal_f", max_obs=500)
    b = library_correlations(panel, "planted_signal_f", max_obs=500)
    assert set(a) == set(b)
    for f in a:
        if math.isfinite(a[f]):
            assert a[f] == b[f]
        else:
            assert not math.isfinite(b[f])


# --------------------------------------------------------------------- #
# screen_prototype                                                      #
# --------------------------------------------------------------------- #
def test_screen_passes_strong_novel_signal(explore_cfg):
    _run(explore_cfg, signal_proto())
    report = screen_prototype(explore_cfg, signal_proto(), DATES)

    assert report.status == "ok"
    assert report.passed is True
    assert report.duplicate_check["duplicated"] is False
    assert report.duplicate_check["max_abs_corr"] < 0.85
    assert len(report.horizons) == len(HORIZONS)
    for row in report.horizons:
        assert row["is_mean_ic"] > 0.8
        assert row["oos_mean_ic"] > 0.4
        assert row["retention_ok"] is True
        assert row["passed"] is True
        assert row["is_ic_ok"] is True and row["oos_ic_ok"] is True
        # right-aligned folds (n_test_days=10, 12 synthetic days): canonical
        # split = last 10 dates OOS, the single earliest date (minus embargo)
        # IS
        assert row["oos_n_obs"] == 10 * len(INSTRUMENTS)
        assert row["is_n_obs"] == 1 * len(INSTRUMENTS)
    assert report.report_path is not None and report.report_path.is_file()
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert report.report_path.with_suffix(".csv").is_file()


def test_screen_rejects_library_duplicate(explore_cfg):
    _run(explore_cfg, duplicate_proto())
    report = screen_prototype(explore_cfg, duplicate_proto(), DATES)

    assert report.status == "rejected_duplicate"
    assert report.passed is False
    assert report.duplicate_check["duplicated"] is True
    assert report.duplicate_check["library_factor"] == "oir"
    assert report.duplicate_check["max_abs_corr"] > 0.85
    assert any("duplicate" in r for r in report.reasons)


def test_screen_panel_factors_flags_wishlist_duplicate(explore_cfg):
    """PANEL_FACTORS dedup catches a copy of a materialized wishlist column."""
    proto = wishlist_duplicate_proto()
    _run(explore_cfg, proto)
    report = screen_prototype(
        explore_cfg, proto, DATES, library_factors=PANEL_FACTORS
    )

    assert report.status == "rejected_duplicate"
    assert report.passed is False
    assert report.duplicate_check["duplicated"] is True
    assert report.duplicate_check["library_factor"] == "large_trade_share_60s"
    assert report.duplicate_check["max_abs_corr"] > 0.85
    # audit trail: the resolved universe spans every panel factor column
    lib = report.duplicate_check["library_factors"]
    assert "large_trade_share_60s" in lib
    assert "oir" in lib and "wdi" in lib
    assert proto.name in lib  # self-exclusion happens inside correlations
    # sibling wishlist columns were scored too
    assert "avg_trade_size_60s" in report.duplicate_check["corrs"]


def test_screen_default_universe_unchanged_misses_wishlist_duplicate(explore_cfg):
    """library_factors=None still dedups against the 12 canonicals ONLY."""
    proto = wishlist_duplicate_proto()
    _run(explore_cfg, proto)
    report = screen_prototype(explore_cfg, proto, DATES)

    assert report.duplicate_check["library_factors"] == list(DEFAULT_FACTORS)
    # the wishlist column is outside the default universe -> not flagged
    assert report.duplicate_check["duplicated"] is False
    assert "large_trade_share_60s" not in report.duplicate_check["corrs"]
    # noise prototype: no duplicate, but no horizon survives IS/OOS either
    assert report.status == "ok"
    assert report.passed is False


def test_screen_explicit_library_list_skips_absent_names(explore_cfg):
    proto = wishlist_duplicate_proto()
    _run(explore_cfg, proto)
    report = screen_prototype(
        explore_cfg, proto, DATES,
        library_factors=["large_trade_share_60s", "not_in_panel"],
    )

    assert report.duplicate_check["duplicated"] is True
    assert report.duplicate_check["library_factor"] == "large_trade_share_60s"
    assert set(report.duplicate_check["corrs"]) == {"large_trade_share_60s"}


def test_screen_fails_weak_signal_without_duplicate_flag(explore_cfg):
    _run(explore_cfg, weak_proto())
    report = screen_prototype(explore_cfg, weak_proto(), DATES)

    assert report.status == "ok"  # not a duplicate...
    assert report.passed is False  # ...but no horizon survives IS/OOS
    assert report.duplicate_check["duplicated"] is False
    assert any("no horizon passed" in r for r in report.reasons)
    assert all(row["passed"] is False for row in report.horizons)


def test_screen_split_is_purged_by_at_least_one_day(explore_cfg):
    _run(explore_cfg, signal_proto())
    report = screen_prototype(explore_cfg, signal_proto(), DATES)

    split = report.split
    assert split["embargo_days"] >= 1
    train, test = split["train_dates"], split["test_dates"]
    assert train and test
    # >= 1 calendar day embargoed strictly between train end and test start
    assert DATES.index(test[0]) - DATES.index(train[-1]) >= 2
    embargoed = set(DATES[DATES.index(train[-1]) + 1 : DATES.index(test[0])])
    assert embargoed and not (embargoed & set(train)) and not (embargoed & set(test))


def test_screen_insufficient_dates(explore_cfg):
    two = DATES[:2]
    _run(explore_cfg, signal_proto())  # partitions for all dates exist
    report = screen_prototype(explore_cfg, signal_proto(), two)
    assert report.status == "insufficient_data"
    assert report.passed is False
    assert any("no purged IS/OOS split" in r for r in report.reasons)


def test_screen_logs_trials_before_thresholds(explore_cfg):
    _run(explore_cfg, signal_proto())
    screen_prototype(explore_cfg, signal_proto(), DATES)
    ledger = TrialLedger(explore_cfg.reports_dir / "trial_ledger.jsonl")
    assert ledger.n_trials("explore_screen") == len(HORIZONS)


def test_screen_missing_partitions_raises(explore_cfg):
    proto = explore_prototype(
        name="never_ran_f", mechanism="m", info_set="mid_px",
        inspiration="i", compute=lambda part: part["mid_px"],
    )
    with pytest.raises(FileNotFoundError, match="hftaf-explore run"):
        screen_prototype(explore_cfg, proto, DATES)


def test_screen_respects_custom_thresholds(explore_cfg):
    """An absurdly tight retention gate flips the verdict to FAIL."""
    _run(explore_cfg, signal_proto())
    tight = ScreenConfig(min_retention=1.5)  # impossible retention
    report = screen_prototype(explore_cfg, signal_proto(), DATES, screen_cfg=tight)
    assert report.passed is False


def test_screen_respects_abs_ic_floor(explore_cfg):
    """Effect-size floor: |IC| below min_abs_ic fails even a significant
    signal; the per-horizon flags record which side missed."""
    _run(explore_cfg, signal_proto())
    # |Spearman IC| <= 1 always, so a 1.5 floor is impossible to meet
    tight = ScreenConfig(min_abs_ic=1.5)
    report = screen_prototype(explore_cfg, signal_proto(), DATES, screen_cfg=tight)
    assert report.passed is False
    assert all(row["is_ic_ok"] is False for row in report.horizons)
    assert all(row["oos_ic_ok"] is False for row in report.horizons)
    assert all(row["passed"] is False for row in report.horizons)
    assert any("|IS mean IC|" in r for r in report.reasons)
    # a floor below the planted signal's IC (~1) keeps the PASS verdict
    lax = ScreenConfig(min_abs_ic=0.03)
    report_lax = screen_prototype(
        explore_cfg, signal_proto(), DATES, screen_cfg=lax
    )
    assert report_lax.passed is True


# --------------------------------------------------------------------- #
# eval v2: descriptive head long/short stats                            #
# --------------------------------------------------------------------- #
def _head_panel(dates=("20250602", "20250603"), n_rows: int = 100) -> pl.DataFrame:
    """Deterministic panel: factor = 0..n_rows-1 per date (exact quantiles),
    label = (factor - mid) * 1e-4 so head returns are exact in bps."""
    records = []
    for date in dates:
        for r in range(n_rows):
            records.append(
                {
                    "date": date,
                    "factor_f": float(r),
                    "fwd_mid_ret_60s": (r - (n_rows - 1) / 2.0) * 1e-4,
                }
            )
    return pl.DataFrame(records)


def test_head_stats_exact_quantile_heads():
    """tau = 1%/5%/10% heads on an arange factor give exact gross bps."""
    panel = _head_panel()  # 2 dates x 100 rows, factor 0..99, mid = 49.5
    rows = head_long_short_stats(panel, "factor_f", 60)
    assert [row["tau"] for row in rows] == [0.01, 0.05, 0.10]
    # rows >= quantile(0.99) = 98.01 -> value 99 only (per date);
    # >= quantile(0.95) = 94.05 -> 95..99; >= quantile(0.90) = 89.1 -> 90..99
    assert [row["n_long"] for row in rows] == [2, 10, 20]
    assert [row["n_short"] for row in rows] == [2, 10, 20]
    # both dates contribute to every head
    for row in rows:
        assert row["n_days_long"] == 2
        assert row["n_days_short"] == 2
    # mean(top) - 49.5: {99} -> 49.5; {95..99} -> 47.5; {90..99} -> 45.0
    for row, expected in zip(rows, (49.5, 47.5, 45.0)):
        assert row["long_gross_bps"] == pytest.approx(expected)
        assert row["short_gross_bps"] == pytest.approx(expected)
        # net = gross - 2 * cost_bps_per_side (default 3bp/side = 6bp RT)
        assert row["long_net_bps"] == pytest.approx(expected - 6.0)
        assert row["short_net_bps"] == pytest.approx(expected - 6.0)


def test_head_stats_custom_cost_per_side():
    panel = _head_panel(dates=("20250602",))
    rows = head_long_short_stats(
        panel, "factor_f", 60, taus=(0.10,), cost_bps_per_side=1.0
    )
    assert len(rows) == 1
    assert rows[0]["long_net_bps"] == pytest.approx(rows[0]["long_gross_bps"] - 2.0)
    zero = head_long_short_stats(
        panel, "factor_f", 60, taus=(0.10,), cost_bps_per_side=0.0
    )
    assert zero[0]["long_net_bps"] == pytest.approx(zero[0]["long_gross_bps"])


def test_head_stats_missing_columns_or_all_null_labels():
    panel = _head_panel(dates=("20250602",))
    assert head_long_short_stats(panel, "no_such_column", 60) == []
    assert head_long_short_stats(panel, "factor_f", 9999) == []  # label absent
    # label column present but all-null -> nothing to score
    nulled = panel.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("fwd_mid_ret_15s")
    )
    assert head_long_short_stats(nulled, "factor_f", 15) == []


def test_screen_horizon_rows_carry_head_stats(explore_cfg):
    """eval v2 wiring: every horizon row reports 3 tau-heads on the OOS
    block; the planted signal makes the long head gross-positive."""
    _run(explore_cfg, signal_proto())
    report = screen_prototype(explore_cfg, signal_proto(), DATES)
    assert report.status == "ok"
    for row in report.horizons:
        heads = row["head_stats"]
        assert [h["tau"] for h in heads] == [0.01, 0.05, 0.10]
        for h in heads:
            assert h["n_long"] > 0 and h["n_short"] > 0
            assert h["n_days_long"] >= 1
            # net = gross - 6bp round trip (fixed 3bp/side)
            assert h["long_net_bps"] == pytest.approx(h["long_gross_bps"] - 6.0)
            assert h["short_net_bps"] == pytest.approx(h["short_gross_bps"] - 6.0)
        # planted signal: top rows carry positive fwd returns at every horizon
        assert heads[-1]["long_gross_bps"] > 0.0  # tau = 10% head
    # the descriptive stats survive into the persisted report
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert all(len(row["head_stats"]) == 3 for row in payload["horizons"])


def test_screen_head_stats_respect_cost_config(explore_cfg):
    """ScreenConfig.cost_bps_per_side flows into the head stats."""
    _run(explore_cfg, signal_proto())
    free = ScreenConfig(cost_bps_per_side=0.0, head_taus=(0.10,))
    report = screen_prototype(explore_cfg, signal_proto(), DATES, screen_cfg=free)
    for row in report.horizons:
        assert len(row["head_stats"]) == 1
        h = row["head_stats"][0]
        assert h["tau"] == 0.10
        assert h["long_net_bps"] == pytest.approx(h["long_gross_bps"])


# --------------------------------------------------------------------- #
# hftaf-explore CLI                                                     #
# --------------------------------------------------------------------- #
@pytest.fixture
def cli_env(explore_cfg, tmp_path):
    """Config YAML + env for driving explore_main() end to end."""
    cfg = explore_cfg
    cfg_yaml = tmp_path / "pipeline-explore.yaml"
    cfg_yaml.write_text(
        "data_roots:\n"
        f"  sse: {cfg.data_roots['sse']}\n"
        f"  szse: {cfg.data_roots['szse']}\n"
        f"out_root: {cfg.out_root}\n"
        f"engine_bin: {cfg.engine_bin}\n"
        "horizons: [15, 30, 60, 300, 900]\n"
        "max_workers: 1\n",
        encoding="utf-8",
    )
    return cfg, cfg_yaml


def _spec_file(tmp_path: Path, name: str = "cli_signal_f", inspiration: str = "cli test") -> Path:
    spec = tmp_path / f"{name}.py"
    spec.write_text(
        "import polars as pl\n"
        "from hft_autofactor.explore.registry import explore_prototype\n\n"
        "PROTOTYPE = explore_prototype(\n"
        f"    name={name!r},\n"
        "    mechanism='planted-signal reader for CLI tests',\n"
        "    info_set='last_px',\n"
        f"    inspiration={inspiration!r},\n"
        "    compute=lambda part: part['last_px'],\n"
        ")\n",
        encoding="utf-8",
    )
    return spec


def test_cli_list_shows_builtins(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    rc = explore_main(["--config", str(cfg_yaml), "list"])
    assert rc == 0
    out = capsys.readouterr().out
    for name in ("log_mid_ret_60s", "spread_z_300s", "depth_imbalance_5l"):
        assert name in out
    assert "prototype(s)" in out


def test_cli_add_persists_spec_and_sidecar(cli_env):
    cfg, cfg_yaml = cli_env
    spec = _spec_file(cfg.out_root.parent)  # tmp_path
    rc = explore_main(["--config", str(cfg_yaml), "add", "--spec", str(spec)])
    assert rc == 0
    assert spec_path(cfg, "cli_signal_f").is_file()
    meta = json.loads(spec_meta_path(cfg, "cli_signal_f").read_text(encoding="utf-8"))
    assert meta["name"] == "cli_signal_f"
    assert meta["mechanism"] and meta["info_set"] and meta["inspiration"]

    # duplicate add refused without --overwrite
    rc2 = explore_main(["--config", str(cfg_yaml), "add", "--spec", str(spec)])
    assert rc2 == 1
    rc3 = explore_main(
        ["--config", str(cfg_yaml), "add", "--spec", str(spec), "--overwrite"]
    )
    assert rc3 == 0


def test_cli_add_refuses_incomplete_spec(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    bad = cfg.out_root.parent / "incomplete.py"
    bad.write_text(
        "from hft_autofactor.explore.registry import explore_prototype\n"
        "PROTOTYPE = dict(name='incomplete_f', mechanism='m', info_set='mid_px',\n"
        "                 inspiration='', compute=lambda part: part['mid_px'])\n",
        encoding="utf-8",
    )
    rc = explore_main(["--config", str(cfg_yaml), "add", "--spec", str(bad)])
    assert rc == 1
    assert not spec_path(cfg, "incomplete_f").exists()
    err = capsys.readouterr().err
    assert "refused" in err and "inspiration" in err


def test_cli_run_and_screen_end_to_end(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    spec = _spec_file(cfg.out_root.parent)
    assert explore_main(["--config", str(cfg_yaml), "add", "--spec", str(spec)]) == 0

    dates_spec = f"{DATES[0]}..{DATES[-1]}"
    capsys.readouterr()
    rc = explore_main(
        ["--config", str(cfg_yaml), "run", "--dates", dates_spec,
         "--protos", "cli_signal_f", "--chunk-days", "5"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "OK" in out and "cli_signal_f" in out
    assert panel_path(cfg, "cli_signal_f", DATES[0]).is_file()

    capsys.readouterr()
    rc2 = explore_main(
        ["--config", str(cfg_yaml), "screen", "--dates", dates_spec,
         "--protos", "cli_signal_f"]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "PASS" in out2 and "cli_signal_f" in out2


def test_cli_screen_library_factors_flag(cli_env, capsys):
    """``--library-factors panel`` flags a wishlist-column copy the default
    (12 canonicals) universe misses; a comma list works too."""
    cfg, cfg_yaml = cli_env
    spec = cfg.out_root.parent / "lts_copy_cli_f.py"
    spec.write_text(
        "from hft_autofactor.explore.registry import explore_prototype\n"
        "PROTOTYPE = explore_prototype(\n"
        "    name='lts_copy_cli_f',\n"
        "    mechanism='copy of a materialized wishlist column',\n"
        "    info_set='large_trade_share_60s',\n"
        "    inspiration='cli test',\n"
        "    compute=lambda part: part['large_trade_share_60s'],\n"
        ")\n",
        encoding="utf-8",
    )
    assert explore_main(["--config", str(cfg_yaml), "add", "--spec", str(spec)]) == 0
    dates_spec = f"{DATES[0]}..{DATES[-1]}"
    assert explore_main(
        ["--config", str(cfg_yaml), "run", "--dates", dates_spec,
         "--protos", "lts_copy_cli_f", "--chunk-days", "5"]
    ) == 0

    # default universe: noise signal fails IS/OOS but NOT as a duplicate
    capsys.readouterr()
    rc_default = explore_main(
        ["--config", str(cfg_yaml), "screen", "--dates", dates_spec,
         "--protos", "lts_copy_cli_f"]
    )
    assert rc_default == 0
    out_default = capsys.readouterr().out
    assert "FAIL" in out_default and "duplicate" not in out_default

    # 'panel' universe: the wishlist column is in scope -> duplicate
    capsys.readouterr()
    rc_panel = explore_main(
        ["--config", str(cfg_yaml), "screen", "--dates", dates_spec,
         "--protos", "lts_copy_cli_f", "--library-factors", "panel"]
    )
    assert rc_panel == 0
    out_panel = capsys.readouterr().out
    assert "FAIL" in out_panel and "duplicate" in out_panel

    # explicit comma list (absent names skipped silently)
    capsys.readouterr()
    rc_list = explore_main(
        ["--config", str(cfg_yaml), "screen", "--dates", dates_spec,
         "--protos", "lts_copy_cli_f",
         "--library-factors", "large_trade_share_60s,missing_col"]
    )
    assert rc_list == 0
    assert "duplicate" in capsys.readouterr().out


def test_cli_run_rejects_leaky_prototype(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    leaky = cfg.out_root.parent / "leaky_cli_f.py"
    leaky.write_text(
        "from hft_autofactor.explore.registry import explore_prototype\n"
        "PROTOTYPE = explore_prototype(\n"
        "    name='leaky_cli_f',\n"
        "    mechanism='canary: forward shift',\n"
        "    info_set='mid_px',\n"
        "    inspiration='mask-test canary analogue',\n"
        "    compute=lambda part: part['mid_px'].shift(-5),\n"
        ")\n",
        encoding="utf-8",
    )
    assert explore_main(["--config", str(cfg_yaml), "add", "--spec", str(leaky)]) == 0

    dates_spec = f"{DATES[0]}..{DATES[-1]}"
    capsys.readouterr()
    rc = explore_main(
        ["--config", str(cfg_yaml), "run", "--dates", dates_spec,
         "--protos", "leaky_cli_f"]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "REJECTED" in out and "causality" in out
    assert not panel_path(cfg, "leaky_cli_f", DATES[0]).exists()


def test_cli_run_unknown_prototype_is_usage_error(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    rc = explore_main(
        ["--config", str(cfg_yaml), "run", "--dates", DATES[0],
         "--protos", "does_not_exist"]
    )
    assert rc == 2
    assert "unknown prototype" in capsys.readouterr().err


def test_cli_screen_missing_partitions_errors(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    spec = _spec_file(cfg.out_root.parent, name="unran_f")
    assert explore_main(["--config", str(cfg_yaml), "add", "--spec", str(spec)]) == 0
    capsys.readouterr()
    rc = explore_main(
        ["--config", str(cfg_yaml), "screen", "--dates", f"{DATES[0]}..{DATES[-1]}",
         "--protos", "unran_f"]
    )
    assert rc == 1
    assert "ERROR" in capsys.readouterr().out


def test_cli_bad_dates_is_usage_error(cli_env, capsys):
    cfg, cfg_yaml = cli_env
    rc = explore_main(
        ["--config", str(cfg_yaml), "run", "--dates", "notadate"]
    )
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_active_correlations_finite_rows_and_minimum():
    panel = pl.DataFrame({"x": [None, np.nan, np.inf, 0., 1e-13, 1., 2., 3.],
                          "y": [0., 0., 0., 0., 0., 3., 2., -np.inf]})
    frac, corrs = active_library_correlations(panel, "x", library_factors=["x", "y", "absent"],
                                             min_active_obs=2)
    assert frac == pytest.approx(3 / 5)
    assert corrs == {"y": pytest.approx(-1)}
    _, corrs = active_library_correlations(panel, "x", library_factors=["y"], min_active_obs=3)
    assert math.isnan(corrs["y"])


def test_active_duplicate_gate_can_be_disabled(explore_cfg):
    proto = explore_prototype(name="gated_oir", mechanism="gate", info_set="oir,last_px",
                              inspiration="test", compute=lambda p: pl.Series(
                                  np.where(p["last_px"].to_numpy() > 1, p["oir"].to_numpy(), 0)))
    _run(explore_cfg, proto)
    report = screen_prototype(explore_cfg, proto, DATES, horizons=[15])
    check = report.duplicate_check
    assert check["max_abs_corr"] < .85
    assert 0 < check["active_frac"] < .25
    assert check["active_library_factor"] == "oir"
    assert check["active_max_abs_corr"] == pytest.approx(1)
    assert any("active-row duplicate" in r for r in report.reasons)
    assert report.status == "rejected_duplicate"
    off = screen_prototype(explore_cfg, proto, DATES, horizons=[15],
                           screen_cfg=ScreenConfig(check_active_corr=False))
    assert not off.duplicate_check["duplicated"]
    assert off.duplicate_check["active_corrs"] == pytest.approx(check["active_corrs"], nan_ok=True)


def test_screen_daily_lags_ledger_and_holdout(explore_cfg, monkeypatch):
    from hft_autofactor.explore import screen

    _run(explore_cfg, signal_proto())
    ledger = TrialLedger(explore_cfg.reports_dir / "trial_ledger.jsonl")
    for i in range(8):
        ledger.log(factor=f"old_{i}", horizon_s=15, params={}, stage="other", metrics={})
    observed = []
    original = screen.ic_stats

    def record(*args, max_lag):
        observed.append(max_lag)
        return original(*args, max_lag=max_lag)

    monkeypatch.setattr(screen, "ic_stats", record)
    sc = ScreenConfig(holdout_days=2, n_test_days=3, ic_nw_max_lag=3,
                      min_is_t=0, min_net_edge_bps=1e10)
    result = screen_prototype(explore_cfg, signal_proto(), DATES[::-1], screen_cfg=sc,
                              ledger=ledger, horizons=[900, 15])
    assert result.split["holdout_dates"] == DATES[-2:]
    assert result.split["test_dates"] == DATES[-5:-2]
    assert observed == [2, 1, 2, 1]
    for n, row in enumerate(result.horizons, start=9):
        assert row["n_trials"] == n
        assert row["effective_is_t_hurdle"] == pytest.approx(t_hurdle(n))
        assert row["non_overlap_edge"]["direction"] == 1
        assert not row["net_edge_ok"] and not row["passed"]
    sc.use_hl_hurdle = False
    sc.min_net_edge_bps = None
    row = screen_prototype(explore_cfg, signal_proto(), DATES, screen_cfg=sc,
                           horizons=[900]).horizons[0]
    assert row["effective_is_t_hurdle"] == 0
    assert row["net_edge_ok"] and row["passed"]


@pytest.mark.parametrize("remaining", [0, 2])
def test_holdout_without_split(explore_cfg, remaining):
    _run(explore_cfg, signal_proto())
    report = screen_prototype(explore_cfg, signal_proto(), DATES,
                              screen_cfg=ScreenConfig(holdout_days=len(DATES)-remaining))
    assert report.status == "insufficient_data"
    assert report.split["holdout_dates"] == DATES[remaining:]


def test_non_overlap_uses_prefix_quantiles_and_independent_trade_clocks():
    records = [(day, inst, ts, val, None if ret is None else ret * 1e-4)
               for day in DATES[:2] for inst in INSTRUMENTS[:2]
               for ts, val, ret in [(-3000, 1, None), (1000, 2, 8), (2000, 3, 100),
                                    (3000, -1, -10), (4000, 4, 12)]]
    panel = pl.DataFrame(records, schema=["date", "instrument", "ts_ms", "x", "fwd_mid_ret_3s"],
                         orient="row").reverse()
    edge = non_overlapping_head_edge(panel, "x", 3, direction=1)
    assert (edge["long_n_trades"], edge["short_n_trades"], edge["n_days"]) == (8, 4, 2)
    assert edge["n_trades"] == 12
    assert edge["gross_bps"] == pytest.approx(10)
    assert edge["best_net_bps"] == pytest.approx(4)
    reverse = non_overlapping_head_edge(panel, "x", 3, direction=-1)
    assert reverse["short_n_trades"] == edge["long_n_trades"]
    assert reverse["net_bps"] == pytest.approx(-16)
    empty = non_overlapping_head_edge(panel, "x", 3, direction=0)
    assert empty["n_trades"] == 0 and math.isnan(empty["best_net_bps"])


def test_screen_cli_options():
    args = build_parser().parse_args(["screen", "--dates", DATES[0], "--ic-nw-max-lag", "1",
                                      "--no-hl-hurdle", "--holdout-days", "2",
                                      "--min-net-edge-bps", "1.5", "--no-check-active-corr",
                                      "--min-active-obs", "50", "--edge-tau", "0.1"])
    assert (args.ic_nw_max_lag, args.hl_hurdle, args.holdout_days) == (1, False, 2)
    assert (args.min_net_edge_bps, args.check_active_corr, args.min_active_obs,
            args.edge_tau) == (1.5, False, 50, .1)
    assert build_parser().parse_args(["screen", "--dates", DATES[0], "--hl-hurdle"]).hl_hurdle
    args = build_parser().parse_args(["round", "--round", "iter003_round1", "--spec-dir", ".",
                                      "--holdout-days", "5"])
    assert args.holdout_days == 5


def test_hurdle_gates_is_and_trade_direction_ignores_oos(explore_cfg, monkeypatch):
    from hft_autofactor.explore import screen

    _run(explore_cfg, signal_proto())
    original = screen.ic_stats
    def controlled_stats(series, *args, **kwargs):
        stats = original(series, *args, **kwargs)
        if series.height == len(INSTRUMENTS):  # canonical one-day IS block
            stats.t_stat_nw = 2.5
            stats.mean_ic = -0.1
        else:
            stats.mean_ic = 0.1
        return stats

    monkeypatch.setattr(screen, "ic_stats", controlled_stats)
    for enabled in (True, False):
        row, = screen_prototype(explore_cfg, signal_proto(), DATES, horizons=[900],
                                screen_cfg=ScreenConfig(use_hl_hurdle=enabled)).horizons
        assert row["is_t_ok"] is (not enabled)
        assert row["non_overlap_edge"]["direction"] == -1
        assert not row["retention_ok"]
