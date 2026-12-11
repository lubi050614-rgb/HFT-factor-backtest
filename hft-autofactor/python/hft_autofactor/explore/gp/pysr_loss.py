"""Shared Julia objective, operators and deterministic Pareto-front fit."""
from collections.abc import Sequence

import numpy as np
import polars as pl

from ...eval.ic import spearman
from .fitness import _sample
from .pysr_compiler import eval_math_np
from .pysr_env import require_pysr

TARGET_MODES: tuple[str, ...] = ("raw", "session_rank", "session_rank_resid")


def input_perturbation_pfs(expr: str, env: dict[str, np.ndarray], *, seed: int = 42,
                           sigma: float = 0.05, max_rows: int = 4096) -> float:
    """Measure rank fidelity under Gaussian and variance-matched heavy-tailed noise."""
    if not env:
        return 0.0
    rows = _sample(np.flatnonzero(np.logical_and.reduce([np.isfinite(x) for x in env.values()])), max_rows)
    if len(rows) < 10:
        return 0.0
    sub_env = {name: x[rows] for name, x in env.items()}
    base = eval_math_np(expr, sub_env)
    if np.isfinite(base).sum() < 10 or np.nanstd(base) <= 1e-12:
        return 0.0
    rng = np.random.default_rng(seed)
    gaussian, student = {}, {}
    for name, x in sub_env.items():
        s = float(np.std(x))
        gaussian[name] = x + rng.normal(0.0, sigma * s, len(x)) if s > 1e-12 else x
        student[name] = x + rng.standard_t(3, len(x)) * (sigma * s / np.sqrt(3.0)) if s > 1e-12 else x
    correlations = [spearman(base, eval_math_np(expr, perturbed)) for perturbed in (gaussian, student)]
    return float(np.clip(min(correlations), 0.0, 1.0)) if np.isfinite(correlations).all() else 0.0


def orthogonal_residual_target(target: np.ndarray, library_vectors: Sequence[np.ndarray], *,
                               resid_weight: float = 0.65, max_fit_rows: int = 50000) -> np.ndarray:
    """Remove a fraction of the training pool's linear projection from the target."""
    if not 0.0 <= resid_weight <= 1.0:
        raise ValueError("resid_weight must be in [0, 1]")
    y = np.asarray(target, dtype=np.float64)
    if not library_vectors or resid_weight == 0:
        return y
    if y.ndim != 1 or max_fit_rows < 1:
        raise ValueError("expected a one-dimensional target and a positive fit limit")
    valid = np.isfinite(y)
    columns = []
    for vector in library_vectors:
        v = np.asarray(vector, dtype=np.float64)
        if v.shape != y.shape:
            raise ValueError("library vectors must align with the target")
        finite = np.isfinite(v)
        observed = v[valid & finite]
        if not observed.size:
            continue
        centered = np.where(finite, v - observed.mean(), 0.0)
        scale = centered[valid].std()
        if scale > 1e-12:
            columns.append(centered / scale)

    mixed = np.where(valid, y, np.nan)
    if columns:
        x = np.column_stack(columns)
        rows = _sample(np.flatnonzero(valid), max_fit_rows)
        beta = np.linalg.lstsq(x[rows], y[rows], rcond=1e-6)[0]
        mixed -= resid_weight * (x @ beta)
    if valid.any():
        values = mixed[valid]
        std = values.std()
        mixed[valid] = (values - values.mean()) / std if std > 1e-12 else 0.0
    return np.ascontiguousarray(mixed)


def session_rank_target(panel: pl.DataFrame, label_col: str, *, mask: np.ndarray | None = None) -> np.ndarray:
    """Standardize average ranks within each training session, preserving row alignment."""
    if label_col not in panel.columns:
        raise ValueError(f"missing label column {label_col!r}")
    label = pl.col(label_col)
    valid = label.is_finite()
    if mask is not None:
        if len(mask) != panel.height:
            raise ValueError("mask length must match panel height")
        valid = valid & pl.Series(mask, dtype=pl.Boolean)
    keys = ["date", "instrument"]
    finite = panel.select(*keys, pl.when(valid).then(label).alias("finite"))
    ranked = finite.select(*keys, pl.col("finite").rank("average").over(keys).alias("rank"))
    centered = ranked.with_columns((pl.col("rank") - pl.col("rank").mean().over(keys)).alias("centered"))
    std = pl.col("centered").std(ddof=0).over(keys)
    target = centered.select(pl.when(std > 1e-12).then(pl.col("centered") / std)).to_series()
    return np.ascontiguousarray(target.to_numpy(), dtype=np.float64)


CORR_LOSS_JULIA = """
function hft_corr_loss(tree, dataset::Dataset{T,L}, options) where {T,L}
    pred, ok = eval_tree_array(tree, dataset.X, options)
    ok || return L(Inf)
    y = dataset.y
    all(isfinite, pred) && all(isfinite, y) || return L(Inf)
    x0 = pred .- sum(pred) / length(pred)
    y0 = y .- sum(y) / length(y)
    vx, vy = sum(abs2, x0), sum(abs2, y0)
    min(vx, vy) / length(y) <= L(1e-12) && return L(1.0)
    r = sum(x0 .* y0) / sqrt(vx) / sqrt(vy)
    return isfinite(r) ? L(1.0) - min(L(1.0), abs(r)) : L(Inf)
end
"""
DEFAULT_BINARY_OPS = ["+", "-", "*", "pdiv(x, y) = x / (abs(y) + typeof(y)(1e-4))"]
DEFAULT_UNARY_OPS = ["tanh", "abs", "slog1p(x) = sign(x) * log1p(abs(x))"]
DEFAULT_NESTED_CONSTRAINTS = {"tanh": {"tanh": 0}, "slog1p": {"slog1p": 0}, "pdiv": {"pdiv": 1}}


BLOCK_ICIR_LOSS_JULIA = """
function hft_block_icir_loss(tree, dataset::Dataset{T,L}, options) where {T,L}
    pred, ok = eval_tree_array(tree, dataset.X, options)
    ok || return L(Inf)
    y = dataset.y
    all(isfinite, pred) && all(isfinite, y) || return L(Inf)
    n = length(y)
    n < 2 && return L(1.0)
    K = n < 10 ? 1 : 5
    rs = L[]
    for k in 1:K
        lo = div((k - 1) * n, K) + 1
        hi = div(k * n, K)
        x, t = view(pred, lo:hi), view(y, lo:hi)
        len = length(x)
        dx, dt = x .- sum(x) / len, t .- sum(t) / len
        vx, vy = sum(abs2, dx), sum(abs2, dt)
        min(vx, vy) / len <= L(1e-12) && continue
        r = sum(dx .* dt) / sqrt(vx) / sqrt(vy)
        isfinite(r) && push!(rs, r)
    end
    K == 1 && return isempty(rs) ? L(1.0) : L(1.0) - min(L(1.0), abs(first(rs)))
    length(rs) < 3 && return L(1.0)
    m = sum(rs) / length(rs)
    sd = sqrt(sum(abs2, rs .- m) / length(rs))
    ir = abs(m) / (sd + L(0.05))
    flips = count(r -> r * m <= 0, rs) / length(rs)
    loss = L(1.0) - ir / (L(1.0) + ir) + L(0.15) * flips
    return isfinite(loss) ? L(loss) : L(Inf)
end
"""


def block_icir_loss_np(pred: np.ndarray, y: np.ndarray, *, n_blocks: int = 5) -> float:
    pred, y = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    if pred.ndim != 1 or pred.shape != y.shape or n_blocks < 1:
        raise ValueError("expected aligned vectors and a positive block count")
    if not (np.isfinite(pred).all() and np.isfinite(y).all()):
        return np.inf
    n = len(y)
    blocks = 1 if n < 2 * n_blocks else n_blocks
    rs = []
    for k in range(blocks):
        sl = slice(k * n // blocks, (k + 1) * n // blocks)
        x, t = pred[sl], y[sl]
        if len(x) < 2:
            continue
        x, t = x - x.mean(), t - t.mean()
        vx, vy = x @ x, t @ t
        if min(vx, vy) / len(x) <= 1e-12:
            continue
        r = (x @ t) / np.sqrt(vx) / np.sqrt(vy)
        if np.isfinite(r):
            rs.append(r)
    if blocks == 1:
        return float(1 - min(1, abs(rs[0]))) if rs else 1.0
    if len(rs) < 3:
        return 1.0
    mean = np.mean(rs)
    ir = abs(mean) / (np.std(rs) + 0.05)
    loss = 1 - ir / (1 + ir) + 0.15 * np.mean(np.asarray(rs) * mean <= 0)
    return float(loss) if np.isfinite(loss) else np.inf


def fit_front(matrix, target, names, *, seed, niterations, populations, population_size,
              maxsize, max_train_rows, template=None, complexity_of_constants=2, parsimony=0.01,
              loss_mode: str = "corr"):
    if loss_mode not in ("corr", "block_icir"):
        raise ValueError(f"unknown PySR loss_mode {loss_mode!r}")
    loss_julia = BLOCK_ICIR_LOSS_JULIA if loss_mode == "block_icir" else CORR_LOSS_JULIA
    if min(population_size, max_train_rows) < 2 or min(niterations, populations) < 1:
        raise ValueError("invalid PySR fit limits")
    rows = np.flatnonzero(np.isfinite(target) & np.isfinite(matrix).all(axis=1))
    if len(rows) < 2:
        raise ValueError("insufficient complete training rows for PySR")
    if len(rows) > max_train_rows:
        rows = rows[np.linspace(0, len(rows) - 1, max_train_rows, dtype=int)]
    pysr, sym = require_pysr()
    objective = (dict(expression_spec=pysr.TemplateExpressionSpec(**template),
                      loss_function_expression=loss_julia) if template else
                 dict(loss_function=loss_julia))
    model = pysr.PySRRegressor(
        **objective, niterations=niterations, populations=populations, population_size=population_size,
        tournament_selection_n=min(10, population_size - 1), maxsize=maxsize,
        complexity_of_constants=complexity_of_constants, parsimony=parsimony,
        binary_operators=DEFAULT_BINARY_OPS, unary_operators=DEFAULT_UNARY_OPS,
        nested_constraints=DEFAULT_NESTED_CONSTRAINTS,
        extra_sympy_mappings={"pdiv": lambda x, y: x / (sym.Abs(y) + 1e-4),
                              "slog1p": lambda x: sym.sign(x) * sym.log(1 + sym.Abs(x))},
        parallelism="serial", deterministic=True, random_state=seed, verbosity=0,
        progress=False, temp_equation_file=True, delete_tempfiles=True,
    )
    model.fit(matrix[rows], target[rows], variable_names=list(names))
    return model.equations_.to_dict("records")
