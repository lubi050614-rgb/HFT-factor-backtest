"""Select regime-gated equations on Inner-Val before opening Dev-Test."""
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import polars as pl

from ...eval.ic import label_column, rank_ic_time_series, spearman
from .. import blend
from ..screen import cross_sectional_spread_edge, non_overlapping_head_edge
from .engine import _report_value
from .fitness import split_gp_dates
from .pysr_compiler import constant_plateau_check, eval_math_np, expand_template_equation
from .pysr_loss import fit_front, input_perturbation_pfs, session_rank_target


@dataclass
class PySRBlendConfig:
    horizon_s: int = 900
    niterations: int = 20
    populations: int = 4
    population_size: int = 30
    maxsize: int = 12
    complexity_of_constants: int = 2
    parsimony: float = 0.01
    max_train_rows: int = 40000
    holdout_days: int = 0
    embargo_days: int = 1
    seed: int = 42
    use_template: bool = True
    clip_z: float = 5.0
    cost_bps_per_side: float = 3.0
    edge_warmup_rows: int = 300
    cs_top_k: int = 3
    label: str = "fwd_mid_ret"
    loss_mode: str = "corr"
    target_mode: str = "raw"


@dataclass
class PySRBlendReport:
    report: dict


def _panel_lag1_retention(panel: pl.DataFrame, score_col: str, lab: str, base_ic: float) -> float:
    if not np.isfinite(base_ic) or base_ic == 0:
        return 0.0
    ics = []
    for group in panel.sort(blend._KEYS).partition_by(["date", "instrument"]):
        ic = spearman(group[score_col].to_numpy()[:-1], group[lab].to_numpy()[1:])
        if np.isfinite(ic):
            ics.append(ic)
    return float(np.clip(np.mean(ics) / base_ic, 0, 1)) if ics else 0.0


def evaluate_pysr_blend(cfg, factors, regime_cols, dates, *, blend_cfg=None) -> PySRBlendReport:
    bc = blend_cfg or PySRBlendConfig()
    if bc.target_mode not in ("raw", "session_rank"):
        raise ValueError(f"unknown PySR target_mode {bc.target_mode!r}")
    if bc.loss_mode not in ("corr", "block_icir"):
        raise ValueError(f"unknown PySR loss_mode {bc.loss_mode!r}")
    h = bc.horizon_s
    lab = label_column(h, bc.label)
    cols = [*factors, *regime_cols]
    if (not factors or len(cols) != len(set(cols)) or
            any(not c or c.startswith(("fwd_", bc.label + "_")) or c in blend._KEYS for c in cols)):
        raise ValueError("expected distinct factor and regime names excluding labels and panel keys")
    if not np.isfinite(bc.clip_z) or bc.clip_z <= 0 or h <= 0:
        raise ValueError("expected positive horizon and finite positive clip_z")
    if bc.edge_warmup_rows < 0 or bc.cs_top_k < 1 or not 0 <= bc.cost_bps_per_side < np.inf:
        raise ValueError("invalid edge configuration")
    split = split_gp_dates(dates, holdout_days=bc.holdout_days, embargo_days=bc.embargo_days)

    def load(days):
        panel = blend.load_multi_factor_panel(cfg, cols, days)
        if set(panel["date"].unique().to_list()) != set(days):
            raise ValueError("partition date mismatch")
        return panel.select(*blend._KEYS, lab, *cols)

    train, val = load(split.inner_train), load(split.inner_val)
    x, v = blend._standardize(train, val, cols, bc.clip_z)
    y = session_rank_target(train, lab) if bc.target_mode == "session_rank" else train[lab].to_numpy()
    # Private symbols keep arbitrary factor names out of the Julia template.
    names = [f"f{i+1}" for i in range(len(factors))] + [f"r{i+1}" for i in range(len(regime_cols))]
    template = None
    if bc.use_template and regime_cols:
        regimes = names[len(factors):]
        weights = [f"w{i+1}" for i in range(len(factors))]
        combine = " + ".join(f"{w}({', '.join(regimes)}) * {f}" for w, f in zip(weights, names))
        template = dict(expressions=weights, variable_names=names, combine=combine)
    front = fit_front(x, y, names, seed=bc.seed, niterations=bc.niterations, populations=bc.populations,
                      population_size=bc.population_size, maxsize=bc.maxsize, max_train_rows=bc.max_train_rows,
                      template=template, complexity_of_constants=bc.complexity_of_constants,
                      parsimony=bc.parsimony, loss_mode=bc.loss_mode)

    def scored(panel, matrix, expr):
        values = eval_math_np(expr, dict(zip(names, matrix.T)))
        return panel.select(*blend._KEYS, lab).with_columns(pl.Series(blend._SCORE, values))

    def stats(panel, days):
        series = rank_ic_time_series(panel, blend._SCORE, h, bc.label)
        return blend._stats(series, h, min(3, len(days) // 3))

    candidates = []
    for record in front:
        expr = record["equation"]
        if template:
            expr = expand_template_equation(expr, combine, dict.fromkeys(weights, regimes))
        training = stats(scored(train, x, expr), split.inner_train)
        val_scored = scored(val, v, expr)
        val_series = rank_ic_time_series(val_scored, blend._SCORE, h, bc.label)
        validation = blend._stats(val_series, h, min(3, len(split.inner_val) // 3))
        validation["input_pfs"] = input_perturbation_pfs(expr, dict(zip(names, v.T)), seed=bc.seed)
        sign = np.sign(validation["mean_ic"])
        aligned = (val_series.filter(pl.col("ic").is_finite()).group_by("instrument")
                   .agg((pl.col("ic").mean() * sign).alias("ic")))["ic"].min()
        validation["min_inst_ic"] = aligned if aligned is not None and np.isfinite(aligned) else None
        validation["lag1_retention"] = _panel_lag1_retention(val_scored, blend._SCORE, lab, validation["mean_ic"])
        base, ic = training["mean_ic"], validation["mean_ic"]
        retention = abs(ic / base) if base else np.nan
        consistent = bool(base * ic > 0)
        robust = constant_plateau_check(expr, lambda s: stats(scored(val, v, s), split.inner_val)["mean_ic"])
        candidates.append(dict(expression=expr, equation=record["equation"], train=training,
                               complexity=int(record.get("complexity", 0)), validation=validation,
                               retention=retention, sign_consistent=consistent,
                               plateau_pass=robust, passed_val_gates=bool(robust and consistent and retention >= .5)))

    def priority(row):
        icir = row["validation"]["icir"]
        ic = row["validation"]["mean_ic"]
        lag = row["validation"]["lag1_retention"]
        lag = lag if np.isfinite(lag) else 0.0
        ipfs = row["validation"]["input_pfs"]
        ipfs = ipfs if np.isfinite(ipfs) else 0.0
        composite = (abs(icir) * (0.4 + 0.3 * lag + 0.3 * ipfs) - 0.005 * row["complexity"]
                     if np.isfinite(icir) else -np.inf)
        row["val_priority_score"] = composite if np.isfinite(composite) else None
        return row["passed_val_gates"], composite, abs(ic) if np.isfinite(ic) else -np.inf

    if not candidates:
        raise ValueError("PySR returned an empty Pareto front")
    selected = max(candidates, key=priority)
    test = load(split.dev_test)
    _, t = blend._standardize(train, test, cols, bc.clip_z)

    def oos(panel, train_ic):
        direction = int(np.sign(train_ic)) if np.isfinite(train_ic) else 0
        opts = dict(direction=direction, cost_bps_per_side=bc.cost_bps_per_side,
                    warmup_rows=bc.edge_warmup_rows, label=bc.label)
        return dict(**stats(panel, split.dev_test), direction=direction,
                    edges_by_tau=[non_overlapping_head_edge(panel, blend._SCORE, h, tau=tau, **opts)
                                  for tau in blend.BlendConfig().taus],
                    cs_edge=cross_sectional_spread_edge(panel, blend._SCORE, h, top_k=bc.cs_top_k, **opts))

    dev = oos(scored(test, t, selected["expression"]), selected["train"]["mean_ic"])
    # Match the existing linear factor blend, with the same train/test dates.
    xf, tf = x[:, :len(factors)], t[:, :len(factors)]
    ridge = blend._fit_weights(xf, train[lab].to_numpy(), None, blend.BlendConfig())
    ridge_train = stats(blend._scored(train, xf, ridge, lab), split.inner_train)
    baseline = oos(blend._scored(test, tf, ridge, lab), ridge_train["mean_ic"])
    dev_days = list(split.inner_train + split.embargo_train_val + split.inner_val +
                    split.embargo_val_test + split.dev_test)
    fold = SimpleNamespace(train_dates=list(split.inner_train), test_dates=list(split.dev_test))
    dyn_bc = blend.BlendConfig(method="dynamic_ridge", embargo_days=bc.embargo_days, clip_z=bc.clip_z,
                               cost_bps_per_side=bc.cost_bps_per_side, edge_warmup_rows=bc.edge_warmup_rows,
                               cs_top_k=bc.cs_top_k, label=bc.label)
    is_panel, oos_panel, dyn_w, diag, _ = blend._dynamic_blend(cfg, list(factors), dev_days, fold, h, lab, dyn_bc)
    dyn_train = stats(is_panel, split.inner_train)
    dynamic = dict(weights=dict(zip(factors, dyn_w)), train=dyn_train, dev_test=oos(oos_panel, dyn_train["mean_ic"]),
                   diagnostics={k: diag[k] for k in ("mean_active_factors", "mean_daily_weight_l1_turnover")})
    report = dict(config=asdict(bc), split=asdict(split), variables=dict(zip(names, cols)),
                  dynamic_ridge_baseline=dynamic,
                  validation_candidates=candidates, selected_expression=selected["expression"],
                  selected_passed_val_gates=selected["passed_val_gates"], dev_test=dev,
                  ridge_baseline=dict(weights=dict(zip(factors, ridge)), train=ridge_train, dev_test=baseline))
    return PySRBlendReport(_report_value(report))
