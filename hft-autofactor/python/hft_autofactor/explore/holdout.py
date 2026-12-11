"""One-shot final evaluation on an embargoed block of trading dates."""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import numpy as np
import polars as pl

from .. import ingest
from ..config import PipelineConfig
from ..eval.gating import TrialLedger, deflated_sharpe_pvalue
from ..eval.ic import label_column, rank_ic_time_series
from .blend import (BlendConfig, _KEYS, _SCORE, _fit_weights, _scored, _standardize,
                    _stats, load_multi_factor_panel)
from .layout import explore_root, reports_dir, sanitize_for_json
from .screen import cross_sectional_spread_edge, non_overlapping_head_edge


@dataclass
class HoldoutConfig:
    holdout_days: int = 4
    embargo_days: int = 1
    method: str = "equal_z"
    ridge_alpha: float = 100.0
    ic_nw_max_lag: int = 3
    taus: tuple[float, ...] = (0.01, 0.02, 0.05)
    edge_tau: float = 0.01
    cost_bps_per_side: float = 3.0
    min_retention: float = 0.50
    min_holdout_t: float = 2.0
    min_dsr: float = 0.95
    min_net_edge_bps: float = 0.0
    label: str = "fwd_mid_ret"
    edge_warmup_rows: int = 0
    cs_top_k: int = 3
    use_cs_edge_gate: bool = False


@dataclass
class HoldoutReport:
    eval_id: str
    factors: list[str]
    horizon_s: int
    method: str
    split: dict
    weights: dict[str, float]
    dev_stats: dict
    holdout_stats: dict
    edges_by_tau: list[dict]
    checks: dict[str, bool]
    passed: bool
    forced_reopen: bool
    report_path: Path | None = None
    cs_edge: dict = field(default_factory=dict)


class HoldoutLockedError(RuntimeError):
    """This evaluation has already opened the specified holdout."""


def _reserve(path: Path, entry: dict, force_unlock: bool) -> bool:
    """Serialize check-and-append across processes. Closing releases the OS lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        reopened = False
        for line in fh:
            prior = json.loads(line)
            if prior["eval_id"] == entry["eval_id"] and prior["holdout_dates"] == entry["holdout_dates"]:
                if not force_unlock:
                    raise HoldoutLockedError(f"{entry['eval_id']} already locked for {entry['holdout_dates']}")
                reopened = True
        fh.write((json.dumps(dict(entry, ts=time.time(), forced_reopen=reopened)) + "\n").encode())
        fh.flush()
        os.fsync(fh.fileno())
    return reopened


def _dsr(series: pl.DataFrame, n_trials: int) -> float:
    """DSR p-value from daily ICs with Pearson kurtosis and direction-aligned skew."""
    arr = series.group_by("date").agg(pl.col("ic").mean()).sort("date")["ic"].to_numpy()
    if len(arr) < 3 or np.ptp(arr) == 0:
        return 1.0
    sr = float(arr.mean() / arr.std(ddof=1))
    z = (arr - arr.mean()) / arr.std()
    return deflated_sharpe_pvalue(sr=abs(sr), n_trials=n_trials, T=len(arr),
                                  skew=float(np.sign(sr) * np.mean(z**3)), kurt=float(np.mean(z**4)))


def evaluate_holdout(cfg: PipelineConfig, factors: Sequence[str], dates: Sequence[str],
                     horizon_s: int, *, holdout_cfg: HoldoutConfig | None = None,
                     eval_id: str | None = None, force_unlock: bool = False,
                     ledger: TrialLedger | None = None) -> HoldoutReport:
    """Fit on development dates, reserve the holdout, and persist its final audit."""
    hc = holdout_cfg or HoldoutConfig()
    factors = list(factors)
    if hc.cs_top_k < 1 or hc.edge_warmup_rows < 0:
        raise ValueError("expected positive cs_top_k and nonnegative edge_warmup_rows")
    if not factors or len(factors) != len(set(factors)) or any(
        not f or Path(f).name != f or f in (".", "..", *_KEYS, *ingest.CANARY_FACTORS)
        or f.startswith((*ingest.LABEL_PREFIXES, hc.label + "_")) for f in factors
    ):
        raise ValueError("expected distinct factor columns excluding labels, canaries and panel keys")
    if eval_id is None:
        eval_id = f"{'+'.join(sorted(factors))}_h{horizon_s}_{hc.method}"
    if not re.fullmatch(r"[\w.+-]+", eval_id):
        raise ValueError("eval_id must be a filename-safe identifier")
    if hc.method not in ("ridge", "equal_z") or hc.holdout_days < 1 or hc.embargo_days < 0:
        raise ValueError("invalid holdout method or split lengths")
    if hc.ic_nw_max_lag < 0 or horizon_s <= 0 or not 0 <= hc.min_dsr <= 1:
        raise ValueError("invalid lag, horizon or DSR threshold")
    if not all(math.isfinite(v) and v >= 0 for v in (
        hc.cost_bps_per_side, hc.ridge_alpha, hc.min_retention, hc.min_holdout_t
    )) or not math.isfinite(hc.min_net_edge_bps):
        raise ValueError("invalid holdout costs, ridge penalty or gate threshold")
    taus = list(dict.fromkeys((*hc.taus, hc.edge_tau)))
    if any(not 0 < tau <= 0.5 for tau in taus):
        raise ValueError("taus must be in (0, 0.5]")

    ordered = sorted(set(dates))
    boundary = hc.holdout_days + hc.embargo_days
    if len(ordered) <= boundary:
        raise ValueError("insufficient dates for development, embargo and holdout")
    dev_dates, test_dates = ordered[:-boundary], ordered[-hc.holdout_days:]
    lab = label_column(horizon_s, hc.label)

    def load_split(days):
        panel = load_multi_factor_panel(cfg, factors, days).select(*_KEYS, lab, *factors)
        if set(panel["date"].unique()) != set(days):
            raise ValueError("panel dates do not match the requested split")
        return panel

    dev, test = load_split(dev_dates), load_split(test_dates)
    bc = BlendConfig(method=hc.method, ridge_alpha=hc.ridge_alpha)
    x, x_test = _standardize(dev, test, factors, bc.clip_z)
    signs = np.zeros(len(factors))
    if hc.method == "equal_z":
        for j, name in enumerate(factors):
            series = rank_ic_time_series(dev, name, horizon_s, hc.label)["ic"]
            signs[j] = np.sign(series.filter(series.is_finite()).mean() or 0.0)
    weights = _fit_weights(x, dev[lab].to_numpy().astype(float), signs, bc)

    def series_for(panel):
        return rank_ic_time_series(panel, _SCORE, horizon_s, hc.label).sort(["date", "instrument"])

    dev_stats = _stats(series_for(_scored(dev, x, weights, lab)), horizon_s,
                       min(hc.ic_nw_max_lag, len(dev_dates) // 3))
    dev_ic = dev_stats["mean_ic"]
    direction = int(np.sign(dev_ic)) if math.isfinite(dev_ic) else 0
    reopened = _reserve(explore_root(cfg) / "holdout_locks.jsonl",
                        dict(eval_id=eval_id, factors=factors, horizon_s=horizon_s,
                             holdout_dates=test_dates), force_unlock)
    scored = _scored(test, x_test, weights, lab)
    series = series_for(scored).filter(pl.col("ic").is_finite())
    lag = min(hc.ic_nw_max_lag, len(test_dates) // 3)
    stats = _stats(series, horizon_s, lag)
    ic = stats["mean_ic"]
    lagged = scored.sort(_KEYS).with_columns(pl.col(_SCORE).shift().over(["date", "instrument"]))
    lag_ic = _stats(series_for(lagged), horizon_s, lag)["mean_ic"]
    inst = series.group_by("instrument").agg(pl.col("ic").mean())["ic"].to_numpy()
    ledger = ledger or TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    n_trials = max(2, ledger.n_trials())
    p = _dsr(series, n_trials)
    lag_retention = math.nan
    if math.isfinite(ic) and ic != 0 and math.isfinite(lag_ic):
        lag_retention = max(0.0, lag_ic / ic)
    stats.update(
        retention=abs(ic / dev_ic) if direction else math.nan,
        lag1_retention=lag_retention,
        inst_sign_agreement=float(np.mean(np.sign(inst) == direction)) if len(inst) else math.nan,
        n_trials=n_trials,
        dsr_pvalue=p,
        dsr=1.0 - p,
    )
    edges = [non_overlapping_head_edge(scored, _SCORE, horizon_s, direction=direction,
                                       tau=t, cost_bps_per_side=hc.cost_bps_per_side,
                                       warmup_rows=hc.edge_warmup_rows, label=hc.label) for t in taus]
    cs_edge = cross_sectional_spread_edge(scored, _SCORE, horizon_s, direction=direction,
                                          top_k=hc.cs_top_k, warmup_rows=hc.edge_warmup_rows,
                                          cost_bps_per_side=hc.cost_bps_per_side, label=hc.label)
    net_edge = (cs_edge["half_spread_net_1x_bps"] if hc.use_cs_edge_gate
                else edges[taus.index(hc.edge_tau)]["best_net_bps"])
    checks = dict(sign_ok=direction * ic > 0, retention_ok=stats["retention"] >= hc.min_retention,
                  holdout_t_ok=abs(stats["t_stat_nw"]) >= hc.min_holdout_t,
                  dsr_ok=stats["dsr"] >= hc.min_dsr,
                  net_edge_ok=net_edge >= hc.min_net_edge_bps)
    split = dict(dev_dates=dev_dates, embargo_dates=ordered[-boundary:-hc.holdout_days],
                 holdout_dates=test_dates, embargo_days=hc.embargo_days)
    stamp = f"{time.time_ns()}_{uuid4().hex[:8]}"
    safe_id = eval_id if len(eval_id) <= 48 else f"{eval_id[:36]}_{uuid4().hex[:8]}"
    path = reports_dir(cfg) / f"holdout_{safe_id}_{test_dates[0]}_{test_dates[-1]}_{stamp}.json"
    report = HoldoutReport(eval_id, factors, horizon_s, hc.method, split, dict(zip(factors, weights)),
                           dev_stats, stats, edges, checks, all(checks.values()), reopened, path, cs_edge=cs_edge)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(asdict(report), report_path=str(path), holdout_config=asdict(hc))
    with path.open("x", encoding="utf-8") as fh:
        json.dump(sanitize_for_json(payload), fh, indent=2, allow_nan=False)
    return report
