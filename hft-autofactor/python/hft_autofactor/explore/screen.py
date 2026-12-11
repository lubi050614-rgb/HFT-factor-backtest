"""Pre-screen for prototypes: RankIC/NW inference, library dedup, IS/OOS.

A cheap gate between "prototype computes" and the full Stage-4 evaluation:

* per-horizon RankIC with Newey-West corrected t (reuses ``eval/ic.py``,
  with a lag cap in days for each split);
* duplication gate: Spearman correlation against the library factor
  columns, ``max |corr| > max_abs_corr (0.85) => duplicate => reject``.
  The dedup universe defaults to the 12 canonical library factors and is
  EXTENSIBLE per call (``library_factors=``): once wishlist columns are
  materialized into the panel, pass ``PANEL_FACTORS`` (or an explicit name
  list) so new candidates are also deduped against them;
* IS/OOS date split with a >= 1-day purge (reuses ``eval/splits.py``):
  purged anchored walk-forward folds, last fold as the canonical split,
  retention via ``is_oos_retention``.

Every screened (prototype, horizon) is appended to the shared trial ledger
BEFORE thresholds are read -- exploration trials count against the zoo's
honest N exactly like Stage-1 candidates.

Each horizon reports descriptive OOS head returns and a non-overlapping
edge aligned to the IS direction. A configured net-edge floor also gates
admission. Reserved holdout dates take no part in screening.
"""
from __future__ import annotations

import inspect
import json
import textwrap
import math
import time
from bisect import insort
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import yaml

from .dev_audit import DevTestAuditLog
from ..config import PipelineConfig
from ..eval import ic
from ..eval.gating import TrialLedger, t_hurdle
from ..eval.ic import ic_stats, label_column, rank_ic_time_series, spearman
from ..eval.splits import is_oos_retention, purged_day_splits
from ..ingest import DEFAULT_FACTORS, factor_columns
from .layout import screen_report_path, sanitize_for_json
from .complexity import audit_spec_complexity, series_quality_metrics
from .registry import Prototype
from .runner import load_explore_panel

__all__ = [
    "PANEL_FACTORS",
    "ScreenConfig",
    "ScreenReport",
    "active_library_correlations",
    "cross_sectional_spread_edge",
    "non_overlapping_head_edge",
    "head_long_short_stats",
    "library_correlations",
    "orthogonal_residual_ic",
    "screen_prototype",
]


class _PanelFactorsSentinel:
    """Sentinel for ``library_factors``: dedup against EVERY factor column
    present in the loaded panel (base/label/channel columns excluded, the
    prototype's own column excluded inside :func:`library_correlations`).
    Use once materialized wishlist columns extend the panel beyond the 12
    canonical library factors."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "PANEL_FACTORS"


#: Pass as ``library_factors`` to dedup against all panel factor columns.
PANEL_FACTORS = _PanelFactorsSentinel()


@dataclass
class ScreenConfig:
    max_abs_corr: float = 0.85     # > this vs any library factor => duplicate
    min_is_t: float = 2.0          # NW t on the IS block (loose pre-screen bar)
    min_oos_t: float = 2.0         # NW t on the pristine OOS block
    min_retention: float = 0.5     # |OOS IC| / |IS IC| with same sign
    embargo_days: int = 1          # purged days between train end and test start
    n_test_days: int = 10          # OOS block size of the walk-forward folds
    # Effect-size floor (2026-08-10 user directive): a horizon passes only if
    # BOTH |IS mean IC| and |OOS mean IC| reach this magnitude, regardless of
    # NW significance.  Kills statistically-significant-but-tiny IC cells that
    # gated/extreme factors pass on a handful of no-fire-free OOS days.
    min_abs_ic: float = 0.03
    max_corr_obs: int = 200_000    # deterministic subsample cap for correlations
    # --- eval v2 (2026-08-05, docs/design/eval-v2-ic-primary.md) ----------
    # IC remains the admission gate; the head long/short stats below are a
    # DESCRIPTIVE companion.  Fixed trading cost of cost_bps_per_side per
    # side (one entry + one exit = 2 * cost_bps_per_side per round trip).
    cost_bps_per_side: float = 3.0
    head_taus: tuple[float, ...] = (0.01, 0.05, 0.10)
    ic_nw_max_lag: int = 3
    check_active_corr: bool = True
    min_active_obs: int = 30
    use_hl_hurdle: bool = True
    holdout_days: int = 0
    min_net_edge_bps: float | None = None
    edge_tau: float = 0.05
    min_finite_frac: float | None = None
    min_active_frac: float | None = None
    max_top1_var_share: float | None = None
    max_spec_cols: int | None = None
    min_lag1_retention: float | None = None
    min_inst_sign_agreement: float | None = None
    resid_basis_factors: tuple[str, ...] = ("oir", "wdi", "ofi_60s", "trade_imbalance_60s")
    min_resid_ic: float | None = None
    min_resid_is_t: float = 2.5
    min_resid_oos_t: float = 1.5
    edge_warmup_rows: int = 0
    cluster_t_by_date: bool = False
    use_dev_audit_oos_hurdle: bool = False
    adjust_horizon_multiplicity: bool = False
    cost_scenarios_bps_per_side: tuple[float, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path, profile: str = "v3_taker") -> ScreenConfig:
        try:
            profiles = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["profiles"]
        except (yaml.YAMLError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}: expected a YAML profiles mapping") from exc
        if profile not in profiles:
            raise ValueError(f"unknown gate profile {profile!r}; available: {list(profiles)}")
        settings = dict(profiles[profile])
        for key in ("head_taus", "resid_basis_factors", "cost_scenarios_bps_per_side"):
            if key in settings:
                settings[key] = tuple(settings[key])
        return cls(**settings)


@dataclass
class ScreenReport:
    prototype: str
    status: str  # "ok" | "rejected_duplicate" | "insufficient_data" | "failed"
    passed: bool
    reasons: list[str] = field(default_factory=list)
    split: dict = field(default_factory=dict)
    duplicate_check: dict = field(default_factory=dict)
    horizons: list[dict] = field(default_factory=list)
    report_path: Path | None = None
    quality: dict = field(default_factory=dict)


def _stride_sample(n: int, max_obs: int) -> np.ndarray | None:
    """Deterministic even-stride subsample index (None => take all)."""
    if max_obs <= 0 or n <= max_obs:
        return None
    return np.unique(
        np.round(np.linspace(0.0, n - 1, max_obs)).astype(np.int64)
    )


def library_correlations(
    panel: pl.DataFrame,
    column: str,
    *,
    library_factors: Sequence[str] = DEFAULT_FACTORS,
    max_obs: int = 200_000,
) -> dict[str, float]:
    """Pooled pairwise-complete Spearman corr of ``column`` vs library factors.

    Labels are never involved, so pooling over all dates leaks nothing.
    Rows beyond ``max_obs`` are reduced by a deterministic even stride.
    Only library columns present in the panel are scored.
    """
    out: dict[str, float] = {}
    for f in library_factors:
        if f == column or f not in panel.columns:
            continue
        pair = (
            panel.select([column, f])
            .drop_nulls(subset=[column, f])
        )
        n = pair.height
        if n < 2:
            out[f] = float("nan")
            continue
        idx = _stride_sample(n, max_obs)
        x = pair[column].to_numpy()
        y = pair[f].to_numpy()
        if idx is not None:
            x, y = x[idx], y[idx]
        out[f] = spearman(x, y)
    return out


def active_library_correlations(
    panel: pl.DataFrame, column: str, *, library_factors: Sequence[str] = DEFAULT_FACTORS,
    max_obs: int = 200_000, zero_eps: float = 1e-12, min_active_obs: int = 30,
) -> tuple[float, dict[str, float]]:
    """Rank finite pairs after restricting to rows where the candidate is active."""
    x = panel[column].to_numpy()
    finite = np.isfinite(x)
    active = finite & (np.abs(x) > zero_eps)
    frac = float(active.sum() / finite.sum()) if finite.any() else float("nan")
    corrs = {}
    for name in library_factors:
        if name == column or name not in panel.columns:
            continue
        y = panel[name].to_numpy()
        rows = np.flatnonzero(active & np.isfinite(y))
        sample = _stride_sample(len(rows), max_obs)
        if sample is not None:
            rows = rows[sample]
        corrs[name] = spearman(x[rows], y[rows]) if len(rows) >= min_active_obs else float("nan")
    return frac, corrs


def _filter_dates(panel: pl.DataFrame, dates: Sequence[str]) -> pl.DataFrame:
    return panel.filter(pl.col("date").is_in(list(dates)))


def head_long_short_stats(
    panel: pl.DataFrame,
    column: str,
    horizon_s: int,
    *,
    taus: Sequence[float] = (0.01, 0.05, 0.10),
    cost_bps_per_side: float = 3.0,
    label: str = "fwd_mid_ret",
) -> list[dict]:
    """Descriptive head long/short stats (eval v2, NOT an admission gate).

    For each ``tau``: rows whose factor value falls in the top ``tau``
    within-day quantile form the LONG head, the bottom ``tau`` the SHORT
    head (quantiles are computed PER DATE so "top 1%" means top 1% of that
    day -- correct for a single-instrument panel where there is no
    cross-section).  Reports gross and net mean forward return per head in
    bps; net subtracts a fixed round-trip cost of ``2 * cost_bps_per_side``.
    Labels are the horizon's ``fwd_mid_ret`` returns; nulls dropped.
    """
    lab = label_column(horizon_s, label)
    if column not in panel.columns or lab not in panel.columns:
        return []
    df = panel.select(["date", column, lab]).filter(pl.col(column).is_finite() & pl.col(lab).is_finite())
    if df.is_empty():
        return []
    round_trip_bps = 2.0 * float(cost_bps_per_side)
    rows: list[dict] = []
    for tau in taus:
        tau = float(tau)
        q = df.group_by("date").agg(
            pl.col(column)
            .quantile(1.0 - tau, interpolation="linear")
            .alias("hi"),
            pl.col(column).quantile(tau, interpolation="linear").alias("lo"),
        )
        j = df.join(q, on="date", how="left")
        top = j.filter(pl.col(column) >= pl.col("hi"))
        bot = j.filter(pl.col(column) <= pl.col("lo"))

        def _mean_bps(part: pl.DataFrame) -> float:
            m = part[lab].mean() if part.height else None
            return float(m) * 1e4 if m is not None and np.isfinite(m) else float("nan")

        long_gross = _mean_bps(top)
        short_gross = -_mean_bps(bot)
        rows.append(
            {
                "tau": tau,
                "long_gross_bps": long_gross,
                "long_net_bps": long_gross - round_trip_bps,
                "short_gross_bps": short_gross,
                "short_net_bps": short_gross - round_trip_bps,
                "n_long": top.height,
                "n_short": bot.height,
                "n_days_long": top["date"].n_unique(),
                "n_days_short": bot["date"].n_unique(),
            }
        )
    return rows


def non_overlapping_head_edge(
    panel: pl.DataFrame, column: str, horizon_s: int, *, direction: int,
    tau: float = 0.05, cost_bps_per_side: float = 3.0, label: str = "fwd_mid_ret",
    warmup_rows: int = 0,
) -> dict:
    """Score each side using expanding session quantiles and its own trade clock."""
    lab = label_column(horizon_s, label)
    cols = ["date", "instrument", "ts_ms", column, lab]
    gains: dict[str, list[float]] = {"long": [], "short": []}
    days = set()
    if direction and all(c in panel.columns for c in cols):
        df = panel.select(cols).filter(pl.col(column).is_finite()).sort("ts_ms")
        for part in df.partition_by(["date", "instrument"]):
            history: list[float] = []
            next_ts = {"long": -float("inf"), "short": -float("inf")}
            for date, _, ts, value, ret in part.iter_rows():
                signal = direction * value
                insort(history, signal)
                if len(history) <= warmup_rows:
                    continue
                # For a sample value, >= linear quantile(q) is equivalent
                # to >= order statistic ceil(q*(n-1)); <= uses floor.
                last = len(history) - 1
                hi = history[math.ceil((1 - tau) * last)]
                lo = history[math.floor(tau * last)]
                for side, selected, sign in (("long", signal >= hi, 1),
                                             ("short", signal <= lo, -1)):
                    if selected and ts >= next_ts[side]:
                        next_ts[side] = ts + horizon_s * 1000
                        if ret is not None and math.isfinite(ret):
                            gains[side].append(sign * ret * 1e4)
                            days.add(date)
    count = sum(map(len, gains.values()))
    gross = sum(map(sum, gains.values())) / count if count else float("nan")
    cost = 2 * cost_bps_per_side
    edge = dict(tau=tau, direction=direction, n_trades=count, n_days=len(days),
                gross_bps=gross, net_bps=gross - cost)
    for side, trades in gains.items():
        mean = float(np.mean(trades)) if trades else float("nan")
        edge.update({f"{side}_n_trades": len(trades), f"{side}_gross_bps": mean,
                     f"{side}_net_bps": mean - cost})
    edge["best_net_bps"] = max((edge[f"{s}_net_bps"] for s in gains if gains[s]),
                               default=float("nan"))
    return edge


def cross_sectional_spread_edge(
    panel: pl.DataFrame, column: str, horizon_s: int, *, direction: int,
    top_k: int = 3, warmup_rows: int = 0, cost_bps_per_side: float = 3.0,
    label: str = "fwd_mid_ret",
) -> dict:
    """Rank finite ETF observations at each timestamp and score disjoint holding periods."""
    lab = label_column(horizon_s, label)
    cols = ["date", "instrument", "ts_ms", column, lab]
    summary = dict(top_k=top_k, warmup_rows=warmup_rows, direction=direction,
                   n_rebalances=0, n_days=0, spread_gross_bps=math.nan, spread_net_2x_bps=math.nan,
                   half_spread_gross_bps=math.nan, half_spread_net_1x_bps=math.nan,
                   long_excess_gross_bps=math.nan, hit_rate=math.nan, daily_spread_sharpe=0.0)
    if direction not in (-1, 1) or not set(cols).issubset(panel.columns):
        return summary
    if top_k < 1 or warmup_rows < 0 or horizon_s <= 0:
        raise ValueError("expected positive top_k and horizon and nonnegative warmup_rows")

    # Descending signed score is ascending raw score when direction is negative.
    snapshots = (
        panel.select(cols).filter(pl.col(column).is_finite() & pl.col(lab).is_finite())
        .sort(["date", "ts_ms", column, "instrument"], descending=[False, False, direction == 1, False])
        .group_by("date", "ts_ms", maintain_order=True)
        .agg(pl.col("instrument").n_unique().alias("count"), pl.len().alias("rows"),
             (pl.col(lab).head(top_k).mean() * 1e4).alias("long"),
             (pl.col(lab).tail(top_k).mean() * 1e4).alias("short"),
             (pl.col(lab).mean() * 1e4).alias("market"))
    )
    spreads, excesses, daily_net = [], [], []
    for day in snapshots.partition_by("date", maintain_order=True):
        next_ts = -math.inf
        day_net = []
        for _, ts, count, rows, long, short, market in day.slice(warmup_rows).iter_rows():
            if ts < next_ts or count < max(4, 2 * top_k):
                continue
            if rows != count:
                raise ValueError("expected one observation per instrument at each rebalance")
            next_ts = ts + horizon_s * 1000
            spread = long - short
            spreads.append(spread)
            excesses.append(long - market)
            day_net.append(0.5 * spread - 2 * cost_bps_per_side)
        if day_net:
            daily_net.append(sum(day_net))
    if spreads:
        gross = float(np.mean(spreads))
        summary.update(n_rebalances=len(spreads), n_days=len(daily_net), spread_gross_bps=gross,
                       spread_net_2x_bps=gross - 4 * cost_bps_per_side, half_spread_gross_bps=gross / 2,
                       half_spread_net_1x_bps=gross / 2 - 2 * cost_bps_per_side,
                       long_excess_gross_bps=float(np.mean(excesses)), hit_rate=float(np.mean(np.array(spreads) > 0)))
    if len(daily_net) >= 2 and np.ptp(daily_net) > 0:
        summary["daily_spread_sharpe"] = float(math.sqrt(242) * np.mean(daily_net) / np.std(daily_net, ddof=1))
    return summary


def _fit_residuals(is_panel, oos_panel, column, basis_factors):
    basis = [b for b in dict.fromkeys(basis_factors) if b != column
             and b in is_panel.columns and b in oos_panel.columns and is_panel.height
             and np.isfinite(is_panel[b].to_numpy()).mean() >= 0.5]
    result = dict(basis_used=basis, r2_is=float("nan"))

    def complete_rows(panel):
        design = np.column_stack([np.ones(panel.height)] + [panel[b].to_numpy() for b in basis])
        values = panel[column].to_numpy()
        valid = np.isfinite(design).all(axis=1) & np.isfinite(values)
        return design[valid], values[valid], valid

    x, y, train_rows = complete_rows(is_panel)
    beta = np.linalg.lstsq(x, y, rcond=None)[0] if len(y) else None
    panels = []
    for panel in (is_panel, oos_panel):
        perp = np.full(panel.height, np.nan)
        if beta is not None:
            matrix, values, rows = (x, y, train_rows) if panel is is_panel else complete_rows(panel)
            prediction = matrix @ beta
            residual = values - prediction
            # Remove cancellation noise per row, including for an exactly spanned factor.
            tolerance = np.finfo(float).eps * (len(beta) + 1) * (np.abs(matrix) @ np.abs(beta) + np.abs(values))
            residual[np.abs(residual) <= tolerance] = 0.
            perp[rows] = residual
            if panel is is_panel:
                total = np.sum((y - y.mean()) ** 2)
                if total > 0:
                    result["r2_is"] = float(1 - residual @ residual / total)
        panels.append(panel.with_columns(pl.Series("f_perp", perp)))
    return result, panels


def _daily_clustered_ic_stats(ic_df: pl.DataFrame, factor: str, horizon_s: int, *, max_lag: int) -> ic.ICStats:
    daily = (ic_df.filter(pl.col("ic").is_finite()).group_by("date")
             .agg(pl.col("ic").mean()).sort("date"))
    return ic.ic_stats(daily, factor, horizon_s, max_lag=max_lag)


def _t_hurdles(sc, n_trials, dev_touches, n_horizons):
    mult = max(1, n_horizons) if sc.adjust_horizon_multiplicity else 1
    is_t, oos_t = sc.min_is_t, sc.min_oos_t
    if sc.use_hl_hurdle:
        is_t = max(is_t, t_hurdle(max(2, n_trials * mult)))
    if sc.use_dev_audit_oos_hurdle and dev_touches is not None:
        oos_t = max(oos_t, t_hurdle(max(2, dev_touches * mult)))
    return is_t, oos_t


def _net_survival(edge, sc):
    best = max((edge[f"{side}_gross_bps"] for side in ("long", "short")
                if edge.get(f"{side}_n_trades", 0) > 0 and np.isfinite(edge.get(f"{side}_gross_bps", np.nan))),
               default=np.nan)
    scenarios = {f"{cost:g}bp": best - 2 * cost for cost in sc.cost_scenarios_bps_per_side}
    passed = sc.min_net_edge_bps is None or all(np.isfinite(net) and net >= sc.min_net_edge_bps
                                                for net in (edge["best_net_bps"], *scenarios.values()))
    return scenarios, passed


def _residual_stats(fit, horizon_s, is_lag, oos_lag, label="fwd_mid_ret", *, cluster_t_by_date=False):
    summary, panels = fit
    result = summary.copy()
    for split, panel, lag in zip(("is", "oos"), panels, (is_lag, oos_lag)):
        series = rank_ic_time_series(panel, "f_perp", horizon_s, label)
        stats = ic.ic_stats(series, "f_perp", horizon_s, max_lag=lag)
        result[f"{split}_mean_ic"] = stats.mean_ic
        result[f"{split}_t_stat_nw"] = (_daily_clustered_ic_stats(series, "f_perp", horizon_s, max_lag=lag)
                                         if cluster_t_by_date else stats).t_stat_nw
    return result


def orthogonal_residual_ic(is_panel, oos_panel, column, horizon_s, *, basis_factors,
                           is_lag, oos_lag, label="fwd_mid_ret") -> dict:
    """Fit on complete IS observations and apply the same coefficients to OOS."""
    fit = _fit_residuals(is_panel, oos_panel, column, basis_factors)
    return _residual_stats(fit, horizon_s, is_lag, oos_lag, label)


def _primary_gates(sc, is_st, oos_st, is_t, oos_t, effective_is_t, effective_oos_t):
    retention_ok = is_oos_retention(
        is_st.mean_ic, oos_st.mean_ic, min_retention=sc.min_retention
    )
    is_t_ok = np.isfinite(is_t) and abs(is_t) >= effective_is_t
    oos_t_ok = np.isfinite(oos_t) and abs(oos_t) >= effective_oos_t
    is_ic_ok = (
        np.isfinite(is_st.mean_ic) and abs(is_st.mean_ic) >= sc.min_abs_ic
    )
    oos_ic_ok = (
        np.isfinite(oos_st.mean_ic) and abs(oos_st.mean_ic) >= sc.min_abs_ic
    )
    return dict(retention_ok=retention_ok, is_t_ok=bool(is_t_ok), oos_t_ok=bool(oos_t_ok),
                is_ic_ok=bool(is_ic_ok), oos_ic_ok=bool(oos_ic_ok))


def _secondary_gates(sc, column, h, oos_panel, lagged, residual_fit, is_lag, oos_lag,
                     is_mean, oos_mean, oos_ic_df):
    direction = int(np.sign(is_mean)) if np.isfinite(is_mean) else 0
    edge = non_overlapping_head_edge(oos_panel, column, h, direction=direction,
                                     tau=sc.edge_tau, cost_bps_per_side=sc.cost_bps_per_side,
                                     warmup_rows=sc.edge_warmup_rows)
    lag_series = rank_ic_time_series(lagged, column, h)["ic"]
    lag_mean = lag_series.filter(lag_series.is_finite()).mean()
    lag_ic = float(lag_mean) if lag_mean is not None else float("nan")
    lag_retention = float("nan")
    if np.isfinite(lag_ic) and np.isfinite(oos_mean) and oos_mean != 0:
        lag_retention = max(0., lag_ic / oos_mean)
    lag_ok = sc.min_lag1_retention is None or lag_retention >= sc.min_lag1_retention
    inst = (oos_ic_df.filter(pl.col("ic").is_finite()).group_by("instrument")
            .agg(pl.col("ic").mean())["ic"].to_numpy())
    agreement = float(np.mean(np.sign(inst) == direction)) if len(inst) >= 2 else float("nan")
    inst_ok = (sc.min_inst_sign_agreement is None or len(inst) < 3
               or agreement >= sc.min_inst_sign_agreement)
    resid = _residual_stats(residual_fit, h, is_lag, oos_lag, cluster_t_by_date=sc.cluster_t_by_date)
    resid_ok = sc.min_resid_ic is None or (
        resid["is_mean_ic"] * resid["oos_mean_ic"] > 0
        and min(abs(resid["is_mean_ic"]), abs(resid["oos_mean_ic"])) >= sc.min_resid_ic
        and abs(resid["is_t_stat_nw"]) >= sc.min_resid_is_t
        and abs(resid["oos_t_stat_nw"]) >= sc.min_resid_oos_t)
    scenarios, net_edge_ok = _net_survival(edge, sc)
    return dict(non_overlap_edge=edge, net_edge_ok=net_edge_ok,
                **({"scenario_net_edges_bps": scenarios} if scenarios else {}),
                lag1_oos_ic=lag_ic, lag1_retention=lag_retention, lag1_ok=lag_ok,
                n_instruments=len(inst), inst_sign_agreement=agreement,
                inst_median_oos_ic=float(np.median(inst)) if len(inst) else float("nan"),
                inst_consistency_ok=inst_ok, resid_stats=resid, resid_ok=resid_ok)


_SECONDARY_CHECKS = ("net_edge_ok", "lag1_ok", "inst_consistency_ok", "resid_ok")


def screen_prototype(
    cfg: PipelineConfig,
    proto: Prototype,
    dates: Sequence[str],
    *,
    horizons: Sequence[int] | None = None,
    screen_cfg: ScreenConfig | None = None,
    ledger: TrialLedger | None = None,
    dev_audit: DevTestAuditLog | None = None,
    library_factors: Sequence[str] | _PanelFactorsSentinel | None = None,
) -> ScreenReport:
    """Run the full pre-screen for one prototype over ``dates``.

    Requires the prototype's augmented partitions (``run_prototype`` first).
    Writes ``reports/screen_{name}_{stamp}.json`` (+ ``.csv`` horizon table)
    under the explore root and returns the :class:`ScreenReport`.

    ``library_factors`` sets the dedup universe: ``None`` (default) = the 12
    canonical library factors (unchanged historical behavior);
    :data:`PANEL_FACTORS` = every factor column present in the loaded panel
    (use once materialized wishlist columns extend the panel); or an explicit
    list of column names (names absent from the panel are skipped). The
    resolved list is recorded in the report's ``duplicate_check`` for audit.
    """
    sc = screen_cfg or ScreenConfig()
    dates_sorted = sorted(set(dates))
    if not dates_sorted and sc.holdout_days <= 0:
        raise ValueError("screen_prototype: no dates given")

    holdout = dates_sorted[-sc.holdout_days:] if sc.holdout_days > 0 else []
    dev_dates = dates_sorted[:-sc.holdout_days] if holdout else dates_sorted
    if not dev_dates:
        report = ScreenReport(proto.name, "insufficient_data", False,
                              reasons=["no purged IS/OOS split possible without development dates"],
                              split={"holdout_dates": holdout})
        _write_screen_report(cfg, proto, dates_sorted, report, sc)
        return report
    panel = load_explore_panel(cfg, proto.name, dev_dates)
    if proto.name not in panel.columns:
        raise ValueError(
            f"explore partitions lack prototype column {proto.name!r}"
        )

    horizons_eff = [
        int(h)
        for h in (horizons or cfg.horizons_s)
        if label_column(int(h)) in panel.columns
    ]

    # ---------------- dedup vs the library factors -------------------- #
    if library_factors is PANEL_FACTORS:
        lib = factor_columns(panel.columns)
    elif library_factors is None:
        lib = list(DEFAULT_FACTORS)
    else:
        lib = list(library_factors)
    corrs = library_correlations(
        panel, proto.name, library_factors=lib, max_obs=sc.max_corr_obs
    )
    abs_corrs = {
        f: (abs(v) if np.isfinite(v) else -1.0) for f, v in corrs.items()
    }
    if abs_corrs:
        worst = max(abs_corrs, key=lambda f: abs_corrs[f])
        max_abs_corr = abs_corrs[worst]
    else:
        worst, max_abs_corr = None, float("nan")
    duplicated = bool(np.isfinite(max_abs_corr) and max_abs_corr > sc.max_abs_corr)
    active_frac, active_corrs = active_library_correlations(
        panel, proto.name, library_factors=lib, max_obs=sc.max_corr_obs,
        min_active_obs=sc.min_active_obs,
    )
    active_abs = {f: abs(v) for f, v in active_corrs.items() if np.isfinite(v)}
    active_worst = max(active_abs, key=active_abs.get, default=None)
    active_max_abs_corr = active_abs.get(active_worst, float("nan"))

    # ---------------- purged IS/OOS split ------------------------------ #
    splits = purged_day_splits(
        dev_dates,
        n_test_days=min(sc.n_test_days, max(1, len(dev_dates) - 2)),
        mode="anchored",
        embargo_days=sc.embargo_days,
    )
    ledger = ledger or TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")

    reasons: list[str] = []
    quality = series_quality_metrics(panel, proto.name)
    for metric, limit, compare in (
        ("finite_frac", sc.min_finite_frac, np.greater_equal),
        ("active_frac", sc.min_active_frac, np.greater_equal),
        ("top1_var_share", sc.max_top1_var_share, np.less_equal),
    ):
        if limit is not None and not compare(quality[metric], limit):
            reasons.append(f"Gate 0 {metric}={quality[metric]:.4g} failed threshold {limit}")
    if sc.max_spec_cols is not None:
        source = (Path(proto.source) if Path(proto.source).is_file()
                  else textwrap.dedent(inspect.getsource(proto.compute)))
        audit = audit_spec_complexity(source, max_cols=sc.max_spec_cols)
        quality["complexity"] = audit
        if not audit["passed"]:
            reasons.append(f"Gate 0 complexity failed: {audit}")
    quality_ok = not reasons
    if duplicated:
        reasons.append(
            f"duplicate of library factor {worst!r} "
            f"(max |corr| = {max_abs_corr:.3f} > {sc.max_abs_corr})"
        )
    if sc.check_active_corr and active_frac < 0.95 and active_max_abs_corr > sc.max_abs_corr:
        duplicated = True
        reasons.append(f"active-row duplicate of {active_worst!r} "
                       f"(|corr| = {active_max_abs_corr:.3f} > {sc.max_abs_corr})")
    duplicate_check = {
        "max_abs_corr": max_abs_corr, "library_factor": worst,
        "threshold": sc.max_abs_corr, "duplicated": duplicated,
        "library_factors": lib, "corrs": corrs, "active_frac": active_frac,
        "active_corrs": active_corrs, "active_library_factor": active_worst,
        "active_max_abs_corr": active_max_abs_corr,
    }
    if not splits:
        report = ScreenReport(
            prototype=proto.name,
            status="insufficient_data",
            passed=False,
            reasons=reasons + [
                f"no purged IS/OOS split possible for {len(dev_dates)} "
                f"dates (n_test_days={sc.n_test_days}, embargo={sc.embargo_days})"
            ],
            split={"holdout_dates": holdout},
            duplicate_check=duplicate_check,
            quality=quality,
        )
        _write_screen_report(cfg, proto, dates_sorted, report, sc)
        return report

    split = splits[-1]  # canonical: anchored walk-forward, last fold
    is_panel = _filter_dates(panel, split.train_dates)
    oos_panel = _filter_dates(panel, split.test_dates)

    active_audit = dev_audit
    if active_audit is None and getattr(cfg, "out_root", None) is not None:
        active_audit = DevTestAuditLog.for_config(cfg)
    if active_audit is not None and horizons_eff:
        active_audit.record_touch(
            caller="screen_prototype", identifier=proto.name, horizon_s=horizons_eff[0],
            val_dates=split.test_dates, n_candidates_evaluated=len(horizons_eff),
            metadata=dict(horizons=horizons_eff, n_train_dates=len(split.train_dates)),
        )

    # ---------------- per-horizon RankIC screen ------------------------ #
    dev_touches = (max(1, active_audit.summary(split.test_dates)["split_touches"])
                   if sc.use_dev_audit_oos_hurdle and active_audit is not None else None)
    horizon_rows: list[dict] = []
    is_lag = min(sc.ic_nw_max_lag, len(split.train_dates) // 3)
    oos_lag = min(sc.ic_nw_max_lag, len(split.test_dates) // 3)
    residual_fit = _fit_residuals(is_panel, oos_panel, proto.name, sc.resid_basis_factors)
    lagged = oos_panel.select("date", "instrument", "ts_ms", proto.name,
                              *[label_column(h) for h in horizons_eff])
    lagged = lagged.sort(["date", "instrument", "ts_ms"]).with_columns(
        pl.col(proto.name).shift(1).over(["date", "instrument"]))
    for h in horizons_eff:
        is_ic_df = rank_ic_time_series(is_panel, proto.name, h)
        is_st = ic_stats(is_ic_df, proto.name, h, max_lag=is_lag)
        oos_ic_df = rank_ic_time_series(oos_panel, proto.name, h)
        oos_st = ic_stats(oos_ic_df, proto.name, h, max_lag=oos_lag)
        is_daily_st = _daily_clustered_ic_stats(is_ic_df, proto.name, h, max_lag=is_lag)
        oos_daily_st = _daily_clustered_ic_stats(oos_ic_df, proto.name, h, max_lag=oos_lag)
        # honest-N bookkeeping: every screened (proto, horizon) is a trial,
        # logged BEFORE thresholds are read
        ledger.log(
            factor=proto.name,
            horizon_s=h,
            params={"stage": "explore_screen"},
            stage="explore_screen",
            metrics={
                "is_mean_ic": is_st.mean_ic,
                "is_t_stat_nw": is_st.t_stat_nw,
                "oos_mean_ic": oos_st.mean_ic,
                "oos_t_stat_nw": oos_st.t_stat_nw,
            },
        )
        n_trials = max(2, ledger.n_trials())
        effective_is_t, effective_oos_t = _t_hurdles(sc, n_trials, dev_touches, len(horizons_eff))
        primary = _primary_gates(sc, is_st, oos_st,
                                 (is_daily_st if sc.cluster_t_by_date else is_st).t_stat_nw,
                                 (oos_daily_st if sc.cluster_t_by_date else oos_st).t_stat_nw,
                                 effective_is_t, effective_oos_t)
        secondary = _secondary_gates(sc, proto.name, h, oos_panel, lagged, residual_fit, is_lag,
                                     oos_lag, is_st.mean_ic, oos_st.mean_ic, oos_ic_df)
        horizon_rows.append(
            {
                "horizon_s": h,
                "effective_is_t_hurdle": effective_is_t,
                "effective_oos_t_hurdle": effective_oos_t,
                "dev_test_split_touches": dev_touches,
                "is_t_stat_daily_nw": is_daily_st.t_stat_nw,
                "oos_t_stat_daily_nw": oos_daily_st.t_stat_nw,
                "n_trials": n_trials,
                **secondary,
                "is_mean_ic": is_st.mean_ic,
                "is_icir": is_st.icir,
                "is_t_stat_nw": is_st.t_stat_nw,
                "is_n_obs": is_st.n_obs,
                "oos_mean_ic": oos_st.mean_ic,
                "oos_icir": oos_st.icir,
                "oos_t_stat_nw": oos_st.t_stat_nw,
                "oos_n_obs": oos_st.n_obs,
                "retention": (
                    abs(oos_st.mean_ic) / abs(is_st.mean_ic)
                    if np.isfinite(is_st.mean_ic) and is_st.mean_ic != 0.0
                    else float("nan")
                ),
                **primary,
                "passed": all(primary.values()) and all(secondary[key] for key in _SECONDARY_CHECKS),
                # eval v2 descriptive companion (NOT part of the gate):
                # head long/short stats on the OOS block, fixed cost
                # sc.cost_bps_per_side per side
                "head_stats": head_long_short_stats(
                    oos_panel,
                    proto.name,
                    h,
                    taus=sc.head_taus,
                    cost_bps_per_side=sc.cost_bps_per_side,
                ),
            }
        )

    any_horizon_passed = any(r["passed"] for r in horizon_rows)
    if not horizons_eff:
        reasons.append("no label columns present for any configured horizon")
    elif not any_horizon_passed:
        for key, description in (("lag1_ok", "lag-1 retention"),
                                 ("inst_consistency_ok", "instrument sign agreement"),
                                 ("resid_ok", "residual IC")):
            failed = [r["horizon_s"] for r in horizon_rows if not r[key]]
            if failed:
                reasons.append(f"{description} failed at horizons {failed}")
        edge_requirement = (f", best net edge >= {sc.min_net_edge_bps} bps"
                            if sc.min_net_edge_bps is not None else "")
        reasons.append(
            "no horizon passed (need IS |t| >= effective_is_t_hurdle, "
            f"OOS |t| >= {effective_oos_t}, retention >= "
            f"{sc.min_retention} with same sign, |IS mean IC| >= "
            f"{sc.min_abs_ic} and |OOS mean IC| >= {sc.min_abs_ic}{edge_requirement})"
        )

    passed = quality_ok and (not duplicated) and any_horizon_passed
    if duplicated and any_horizon_passed:
        reasons.append("signal present but already covered by the library")

    status = "rejected_duplicate" if duplicated else "ok"
    report = ScreenReport(
        prototype=proto.name,
        status=status,
        passed=passed,
        reasons=reasons,
        split={
            "holdout_dates": holdout,
            "train_dates": list(split.train_dates),
            "test_dates": list(split.test_dates),
            "embargo_days": sc.embargo_days,
            "mode": "anchored",
        },
        duplicate_check=duplicate_check,
        horizons=horizon_rows,
        quality=quality,
    )
    _write_screen_report(cfg, proto, dates_sorted, report, sc)
    return report


def _write_screen_report(
    cfg: PipelineConfig, proto: Prototype, dates: list[str], report: ScreenReport,
    sc: ScreenConfig,
) -> Path:
    path = screen_report_path(cfg, proto.name, dates)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prototype": proto.metadata_dict(),
        "status": report.status,
        "passed": report.passed,
        "reasons": report.reasons,
        "dates": dates,
        "split": report.split,
        "screen_config": asdict(sc),
        "quality": report.quality,
        "duplicate_check": report.duplicate_check,
        "horizons": report.horizons,
    }
    path.write_text(
        json.dumps(sanitize_for_json(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if report.horizons:
        # CSV is flat: serialize the nested eval-v2 head_stats column to a
        # JSON string (the JSON report keeps the structured form)
        csv_rows = [
            {
                k: (json.dumps(sanitize_for_json(v), ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                for k, v in row.items()
            }
            for row in report.horizons
        ]
        pl.DataFrame(csv_rows).write_csv(path.with_suffix(".csv"))
    report.report_path = path
    return path
