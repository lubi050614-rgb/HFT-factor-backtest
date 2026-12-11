"""Causal factor blends and leave-one-factor-out evaluation on a purged split."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from numbers import Real
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from .dev_audit import DevTestAuditLog
from ..eval.gating import TrialLedger
from .. import ingest
from ..config import PipelineConfig
from ..eval.ic import ic_stats, label_column, rank_ic_time_series
from ..eval.splits import purged_day_splits
from .layout import panel_path, reports_dir, sanitize_for_json
from .screen import cross_sectional_spread_edge, non_overlapping_head_edge


@dataclass
class BlendConfig:
    method: str = "ridge"
    ridge_alpha: float = 100.0
    clip_z: float = 5.0
    n_test_days: int = 10
    embargo_days: int = 1
    holdout_days: int = 0
    ic_nw_max_lag: int = 3
    taus: tuple[float, ...] = (0.01, 0.02, 0.05)
    cost_bps_per_side: float = 3.0
    label: str = "fwd_mid_ret"
    edge_warmup_rows: int = 0
    cs_top_k: int = 3
    dyn_window_days: int = 15
    dyn_top_k: int | None = None
    dyn_min_icir: float = 0.0
    dyn_shrinkage: float = 0.25
    dyn_ema_gamma: float = 0.35
    dyn_max_weight: float | None = None


@dataclass
class BlendReport:
    factors: list[str]
    horizon_s: int
    method: str
    split: dict
    weights: dict[str, float]
    is_stats: dict
    oos_stats: dict
    edges_by_tau: list[dict]
    marginal_contributions: dict[str, dict]
    report_path: Path | None = None
    cs_edge: dict = field(default_factory=dict)
    dynamic_diagnostics: dict = field(default_factory=dict)


_KEYS = ["date", "instrument", "ts_ms"]
_SCORE = "blend_score"


def load_multi_factor_panel(cfg: PipelineConfig, factors: Sequence[str],
                            dates: Sequence[str]) -> pl.DataFrame:
    panel = ingest.load_panel(cfg, dates)
    for name in factors:
        if name in panel.columns:
            continue
        parts = []
        for date in dates:
            path = panel_path(cfg, name, date)
            if not path.is_file():
                raise FileNotFoundError(f"missing explore partition for {name!r}: {path}")
            try:
                parts.append(pl.read_parquet(path, columns=[*_KEYS, name]))
            except pl.exceptions.ColumnNotFoundError as exc:
                raise FileNotFoundError(f"missing factor {name!r} in {path}") from exc
        panel = panel.join(pl.concat(parts, how="vertical_relaxed"), on=_KEYS,
                           how="left", validate="m:1")
    return panel


def _standardize(train, test, factors, clip):
    """Keep missing entries as NaN until the subset of factors is known."""
    matrices = [np.empty((p.height, len(factors))) for p in (train, test)]
    for j, name in enumerate(factors):
        values = train[name].to_numpy().astype(float)
        finite = values[np.isfinite(values)]
        mean, std = (finite.mean(), finite.std()) if finite.size else (0., 0.)
        for matrix, raw in zip(matrices, (values, test[name].to_numpy().astype(float))):
            valid = np.isfinite(raw)
            matrix[:, j] = np.nan
            matrix[valid, j] = np.clip((raw[valid] - mean) / std, -clip, clip) if std else 0.
    return matrices


def _fit_weights(x, y, signs, config):
    if config.method == "equal_z":
        w = signs
    else:
        valid = np.isfinite(y) & np.isfinite(x).any(axis=1)
        design = np.nan_to_num(x[valid])
        target = y[valid]
        w = np.zeros(x.shape[1])
        if target.size and target.std() > 0:
            target = (target - target.mean()) / target.std()
            gram = design.T @ design + config.ridge_alpha * np.eye(x.shape[1])
            try:
                w = np.linalg.solve(gram, design.T @ target)
            except np.linalg.LinAlgError:
                # An unregularized fit may have collinear or constant factors.
                w = np.linalg.lstsq(design, target, rcond=None)[0]
    norm = np.abs(w).sum()
    return w / norm if norm else w


def _scored(panel, matrix, weights, lab):
    scores = np.nan_to_num(matrix) @ weights
    scores[~np.isfinite(matrix).any(axis=1)] = np.nan
    return panel.select(*_KEYS, lab).with_columns(pl.Series(_SCORE, scores))


def _stats(series, horizon, lag):
    stats = ic_stats(series, _SCORE, horizon, max_lag=lag)
    return {key: getattr(stats, key) for key in ("mean_ic", "icir", "t_stat_nw", "n_obs")}


def _window_fit_inputs(x, session_ics, dates, factors):
    # Missing standardized values contribute zero, as they do when scoring.
    coverage = np.isfinite(x).mean(axis=0) if len(x) else np.zeros(len(factors))
    centered = np.nan_to_num(x)
    if len(centered):
        centered -= centered.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    centered /= np.where(norms > 0, norms, 1.)
    corr = centered.T @ centered
    corr = np.clip((corr + corr.T) * 0.5, -1., 1.)
    np.fill_diagonal(corr, 1.)

    means = np.full(len(factors), np.nan)
    icirs = np.full(len(factors), np.nan)
    for j, name in enumerate(factors):
        vals = [v for day in dates for v in session_ics[name].get(day, ())]
        if vals:
            raw_mean = float(np.mean(vals))
            means[j] = raw_mean * float(coverage[j])
            std = np.std(vals, ddof=1) if len(vals) >= 2 else 0.
            if std > 0:
                icirs[j] = raw_mean / std
    return corr, means, icirs


def _cap_l1_weights(weights, active, max_weight):
    if max_weight is None or not active:
        return weights
    vals = weights[active].copy()
    norm = np.abs(vals).sum()
    if norm <= 0:
        return weights
    vals /= norm
    cap = max(float(max_weight), 1.0 / len(active))
    if cap >= 1.0 or np.abs(vals).max() <= cap + 1e-12:
        out = np.zeros_like(weights)
        out[active] = vals
        return out
    signs = np.sign(vals)
    mags = np.abs(vals)
    capped = np.zeros(len(active), dtype=bool)
    for _ in range(len(active)):
        over = (~capped) & (mags > cap + 1e-12)
        if not over.any():
            break
        capped |= over
        mags[capped] = cap
        remaining = max(0.0, 1.0 - mags[capped].sum())
        free = ~capped
        if not free.any():
            break
        free_sum = mags[free].sum()
        if free_sum > 0:
            mags[free] *= remaining / free_sum
        else:
            mags[free] = remaining / free.sum()
    out = np.zeros_like(weights)
    out[active] = signs * mags
    return out


def _shrinkage_weights(corr, means, active, rho, max_weight=None):
    weights = np.zeros(len(means))
    if active:
        gram = (1. - rho) * corr[np.ix_(active, active)] + rho * np.eye(len(active))
        try:
            fit = np.linalg.solve(gram, means[active])
        except np.linalg.LinAlgError:
            fit = np.linalg.lstsq(gram, means[active], rcond=None)[0]
        norm = np.abs(fit).sum()
        weights[active] = fit / norm if norm else fit
        weights = _cap_l1_weights(weights, active, max_weight)
    return weights


def _daily_weights(corr, means, icirs, subset, prev, bc):
    finite = [j for j in subset if np.isfinite(means[j])]
    active = finite
    if bc.dyn_min_icir:
        active = [j for j in finite if np.isfinite(icirs[j]) and abs(icirs[j]) >= bc.dyn_min_icir]
    active = active or finite
    if bc.dyn_top_k and len(active) > bc.dyn_top_k:
        active = sorted(active, key=lambda j: (
            -abs(icirs[j]) if np.isfinite(icirs[j]) else np.inf, -abs(means[j]), j
        ))[:bc.dyn_top_k]
    weights = _shrinkage_weights(corr, means, active, bc.dyn_shrinkage, bc.dyn_max_weight)[subset]
    if prev is not None:
        weights = (1. - bc.dyn_ema_gamma) * prev + bc.dyn_ema_gamma * weights
        norm = np.abs(weights).sum()
        if norm:
            weights /= norm
    return weights, len(active)


def _load_dynamic_parts(cfg, factors, dev, fold, lab):
    # Load each date against its own base schema. Embargo partitions are optional.
    required = set(fold.train_dates + fold.test_dates)
    parts = {}
    for day in dev:
        if day not in required:
            path = cfg.parquet_path(day)
            if not path.is_file():
                continue
            schema = pl.read_parquet_schema(path)
            if any(f not in schema and not panel_path(cfg, f, day).is_file() for f in factors):
                continue
        parts[day] = load_multi_factor_panel(cfg, factors, [day]).select(*_KEYS, lab, *factors).sort(_KEYS)

    return parts


def _dynamic_blend(cfg, factors, dev, fold, horizon, lab, bc, *, parts=None):
    if parts is None:
        parts = _load_dynamic_parts(cfg, factors, dev, fold, lab)
    panel = pl.concat(list(parts.values()), how="vertical_relaxed")
    session_ics = {}
    for name in factors:
        series = rank_ic_time_series(panel, name, horizon, bc.label)
        lookup = {}
        for day, ic in series.filter(pl.col("ic").is_finite()).select("date", "ic").iter_rows():
            lookup.setdefault(day, []).append(ic)
        session_ics[name] = lookup
    del panel

    train = pl.concat([parts[d] for d in fold.train_dates], how="vertical_relaxed")
    x_train, _ = _standardize(train, train.head(0), factors, bc.clip_z)
    corr, means, _ = _window_fit_inputs(x_train, session_ics, fold.train_dates, factors)
    train_w = _shrinkage_weights(corr, means, np.flatnonzero(np.isfinite(means)).tolist(),
                                 bc.dyn_shrinkage, bc.dyn_max_weight)
    is_panel = _scored(train, x_train, train_w, lab)
    del train, x_train

    # Full and leave-one-out fits share window standardization, correlation and ICs.
    indices = np.arange(len(factors))
    subsets = {None: indices}
    if len(factors) >= 2:
        subsets.update({name: indices[indices != j] for j, name in enumerate(factors)})
    previous = {}
    scored = {key: [] for key in subsets}
    windows, daily = {}, {}
    counts, turnover = [], []
    for day in fold.test_dates:
        end = max(0, dev.index(day) - bc.embargo_days)
        dates = [d for d in dev[max(0, end - bc.dyn_window_days):end] if d in parts]
        windows[day] = dates or list(fold.train_dates)
        window = pl.concat([parts[d] for d in windows[day]], how="vertical_relaxed")
        x_win, x_day = _standardize(window, parts[day], factors, bc.clip_z)
        corr, means, icirs = _window_fit_inputs(x_win, session_ics, windows[day], factors)
        del window, x_win
        for key, subset in subsets.items():
            prev = previous.get(key)
            weights, count = _daily_weights(corr, means, icirs, subset, prev, bc)
            previous[key] = weights
            scored[key].append(_scored(parts[day], x_day[:, subset], weights, lab))
            if key is None:
                daily[day] = dict(zip(factors, weights))
                counts.append(count)
                if prev is not None:
                    turnover.append(np.abs(weights - prev).sum())
    diagnostics = dict(per_day_weights=daily, window_dates_by_day=windows,
                       mean_active_factors=float(np.mean(counts)),
                       mean_daily_weight_l1_turnover=float(np.mean(turnover)) if turnover else 0.)
    mean_w = np.mean([list(row.values()) for row in daily.values()], axis=0)
    panels = {key: pl.concat(frames, how="vertical_relaxed").sort(_KEYS) for key, frames in scored.items()}
    return is_panel, panels.pop(None), mean_w, diagnostics, panels


def evaluate_blend(cfg: PipelineConfig, factors: Sequence[str], dates: Sequence[str],
                   horizon_s: int, *, blend_cfg: BlendConfig | None = None,
                   ledger: TrialLedger | None = None, dev_audit: DevTestAuditLog | None = None) -> BlendReport:
    """Fit on the last anchored fold's training dates and evaluate its test block."""
    bc = blend_cfg or BlendConfig()
    factors = list(factors)
    if bc.cs_top_k < 1 or bc.edge_warmup_rows < 0:
        raise ValueError("expected positive cs_top_k and nonnegative edge_warmup_rows")
    ordered = sorted(set(dates))
    lab = label_column(horizon_s, bc.label)
    if not factors or len(set(factors)) != len(factors) or any(not f for f in factors):
        raise ValueError("expected distinct, nonempty factor names")
    if any(f.startswith((*ingest.LABEL_PREFIXES, bc.label + "_")) or f in _KEYS for f in factors):
        raise ValueError("factor names cannot include labels or panel keys")
    if bc.method not in ("ridge", "equal_z", "dynamic_ridge"):
        raise ValueError(f"unknown blend method {bc.method!r}")
    for key in ("dyn_window_days", "dyn_top_k"):
        value = getattr(bc, key)
        if key == "dyn_top_k" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(bc.dyn_min_icir, Real) or not np.isfinite(bc.dyn_min_icir) or bc.dyn_min_icir < 0:
        raise ValueError("dyn_min_icir must be finite and nonnegative")
    for key in ("dyn_shrinkage", "dyn_ema_gamma", "dyn_max_weight"):
        value = getattr(bc, key)
        if key == "dyn_max_weight" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if not np.isfinite(bc.ridge_alpha) or bc.ridge_alpha < 0:
        raise ValueError("ridge_alpha must be finite and nonnegative")
    if not np.isfinite(bc.clip_z) or bc.clip_z <= 0:
        raise ValueError("clip_z must be finite and positive")
    if bc.holdout_days < 0 or bc.ic_nw_max_lag < 0 or horizon_s <= 0:
        raise ValueError("expected nonnegative holdout and lag and a positive horizon")
    if not bc.taus or any(not 0 < tau <= 0.5 for tau in bc.taus):
        raise ValueError("taus must be in (0, 0.5]")
    if not np.isfinite(bc.cost_bps_per_side) or bc.cost_bps_per_side < 0:
        raise ValueError("cost_bps_per_side must be finite and nonnegative")

    dev = ordered[:-bc.holdout_days] if bc.holdout_days else ordered
    folds = purged_day_splits(dev, n_test_days=bc.n_test_days, embargo_days=bc.embargo_days)
    if not folds:
        raise ValueError("insufficient development dates for the requested purged split")
    fold = folds[-1]
    if bc.method == "dynamic_ridge":
        parts = _load_dynamic_parts(cfg, factors, dev, fold, lab)
    else:
        train, test = (load_multi_factor_panel(cfg, factors, days).select(*_KEYS, lab, *factors)
                       for days in (fold.train_dates, fold.test_dates))

    n_variants = 1 + (len(factors) if len(factors) >= 2 else 0)
    identifier = "+".join(factors)
    active_ledger = ledger or TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    active_ledger.log(
        factor=identifier, horizon_s=horizon_s, stage="explore_blend", n_trials_weight=n_variants,
        params=dict(method=bc.method, factors=factors, n_variants=n_variants), metrics={},
    )
    active_audit = dev_audit or DevTestAuditLog.for_config(cfg)
    active_audit.record_touch(
        caller="evaluate_blend", identifier=identifier, horizon_s=horizon_s,
        val_dates=fold.test_dates, n_candidates_evaluated=n_variants,
        metadata=dict(method=bc.method, factors=factors),
    )
    diagnostics = {}
    if bc.method == "dynamic_ridge":
        is_panel, oos_panel, weights, diagnostics, reduced_panels = _dynamic_blend(
            cfg, factors, dev, fold, horizon_s, lab, bc, parts=parts)
    else:
        x_train, x_test = _standardize(train, test, factors, bc.clip_z)
        y = train[lab].to_numpy().astype(float)
        signs = np.zeros(len(factors))
        if bc.method == "equal_z":
            for j, name in enumerate(factors):
                series = rank_ic_time_series(train, name, horizon_s, bc.label)["ic"]
                mean = series.filter(series.is_finite()).mean()
                signs[j] = np.sign(mean) if mean is not None else 0.

        weights = _fit_weights(x_train, y, signs, bc)
        is_panel = _scored(train, x_train, weights, lab)
        oos_panel = _scored(test, x_test, weights, lab)

    def ic_series(panel):
        return rank_ic_time_series(panel, _SCORE, horizon_s, bc.label)

    is_lag = min(bc.ic_nw_max_lag, len(fold.train_dates) // 3)
    oos_lag = min(bc.ic_nw_max_lag, len(fold.test_dates) // 3)
    is_stats = _stats(ic_series(is_panel), horizon_s, is_lag)
    series = ic_series(oos_panel)
    oos_stats = _stats(series, horizon_s, oos_lag)
    is_ic, oos_ic = is_stats["mean_ic"], oos_stats["mean_ic"]
    direction = int(np.sign(is_ic)) if np.isfinite(is_ic) else 0

    lagged = oos_panel.sort(_KEYS).with_columns(pl.col(_SCORE).shift().over(["date", "instrument"]))
    lag_ic = _stats(ic_series(lagged), horizon_s, oos_lag)["mean_ic"]
    inst = (series.filter(pl.col("ic").is_finite()).group_by("instrument")
            .agg(pl.col("ic").mean())["ic"].to_numpy())
    lag_retention = np.nan
    if np.isfinite(lag_ic) and np.isfinite(oos_ic) and oos_ic != 0:
        lag_retention = max(0., lag_ic / oos_ic)
    oos_stats.update(
        retention=abs(oos_ic / is_ic) if is_ic else np.nan,
        lag1_oos_ic=lag_ic,
        lag1_retention=lag_retention,
        n_instruments=len(inst),
        inst_sign_agreement=float(np.mean(np.sign(inst) == direction)) if len(inst) >= 2 else np.nan,
        inst_median_oos_ic=float(np.median(inst)) if len(inst) else np.nan,
    )
    edges = [non_overlapping_head_edge(oos_panel, _SCORE, horizon_s, direction=direction,
                                       tau=tau, cost_bps_per_side=bc.cost_bps_per_side,
                                       warmup_rows=bc.edge_warmup_rows, label=bc.label) for tau in bc.taus]
    cs_edge = cross_sectional_spread_edge(oos_panel, _SCORE, horizon_s, direction=direction,
                                          top_k=bc.cs_top_k, warmup_rows=bc.edge_warmup_rows,
                                          cost_bps_per_side=bc.cost_bps_per_side, label=bc.label)
    marginal = {}
    if len(factors) >= 2:
        for j, name in enumerate(factors):
            if bc.method == "dynamic_ridge":
                scores = reduced_panels.pop(name)
            else:
                keep = np.arange(len(factors)) != j
                reduced = _fit_weights(x_train[:, keep], y, signs[keep], bc)
                scores = _scored(test, x_test[:, keep], reduced, lab)
            without = _stats(ic_series(scores), horizon_s, oos_lag)
            marginal[name] = dict(without_oos_ic=without["mean_ic"], without_oos_icir=without["icir"],
                                  delta_abs_oos_ic=abs(oos_ic) - abs(without["mean_ic"]),
                                  delta_oos_icir=abs(oos_stats["icir"]) - abs(without["icir"]))

    split = dict(train_dates=list(fold.train_dates), test_dates=list(fold.test_dates),
                 holdout_dates=ordered[len(dev):], embargo_days=bc.embargo_days, mode="anchored")
    report = BlendReport(factors, horizon_s, bc.method, split, dict(zip(factors, weights)),
                         is_stats, oos_stats, edges, marginal, cs_edge=cs_edge,
                         dynamic_diagnostics=diagnostics)
    path = reports_dir(cfg) / f"blend_h{horizon_s}_{ordered[0]}_{ordered[-1]}_{time.time_ns()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(asdict(report), report_path=str(path), blend_config=asdict(bc))
    path.write_text(json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False), encoding="utf-8")
    report.report_path = path
    return report
