"""All reductions use trading dates on axis 0 or same-day peers on axis 1."""
from dataclasses import dataclass
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .types import ColType, MIN_CORR_WINDOW, MIN_STAT_WINDOW

D, M, P, W = ColType.DIR, ColType.MAG, ColType.PX, ColType.WIN
DM, DP, ANY = (D, M), (D, P), (D, M, P)


@dataclass(frozen=True)
class EvalContext:
    tradable_mask: np.ndarray
    industry_codes: np.ndarray
    barra_exposures: np.ndarray | None = None


@dataclass(frozen=True)
class Operator:
    args: tuple
    out_type: ColType = D
    min_w: int = 1
    is_cs: bool = False
    distinct: bool = False

    @property
    def arg_types(self):
        return tuple(a if isinstance(a, tuple) else (a,) for a in self.args)


OPERATORS = {
    "ts_log_ret": Operator((P, W)),
    "ts_range_pos": Operator((P, W), min_w=MIN_STAT_WINDOW),
    "ts_zscore": Operator((ANY, W), min_w=3),
    "ts_mean": Operator((D, W)),
    "ts_std": Operator((DM, W), M, 3),
    "ts_delta": Operator((DM, W)),
    "ts_ema_diff": Operator((DP, W, W)),
    "ts_rank": Operator((DM, W), min_w=3),
    "ts_decay_lin": Operator((D, W), min_w=3),
    "ts_pos_frac": Operator((D, W), min_w=3),
    "ts_corr": Operator((DM, DM, W), min_w=MIN_CORR_WINDOW, distinct=True),
    **{k: Operator((DM,), is_cs=True) for k in
       ("cs_rank", "cs_zscore", "cs_demean", "cs_ind_neutral", "cs_barra_neutral")},
    **{k: Operator((D,)) for k in ("neg", "tanh_clip", "signed_log1p")},
    **{k: Operator((D,), M) for k in ("pos_part", "neg_part")},
    **{k: Operator((D, D), is_cs=True, distinct=True) for k in ("add_cs", "sub_cs")},
    "mul_mag": Operator((D, M)),
    "div_mag": Operator((D, M)),
    "px_log_ratio": Operator((P, P), distinct=True),
    "log_ratio": Operator((M, M), distinct=True),
    "agree_gate": Operator((D, D), distinct=True),
    "gate_high": Operator((D, M, W), min_w=3),
    "gate_low": Operator((D, M, W), min_w=3),
}


def min_periods(w):
    return 1 if w == 1 else max(2, (7 * w + 9) // 10)


def _ema(x, w):
    state = np.full(x.shape[1], np.nan)
    out = np.empty_like(x)
    for i, row in enumerate(x):
        update = np.where(np.isnan(state), row, state + (2 / (w + 1)) * (row - state))
        state = np.where(np.isfinite(row), update, state)
        out[i] = np.where(np.isfinite(row), state, np.nan)
    return out


def _windows(x, start, stop, w):
    block = x[max(0, start-w+1):stop]
    if start < w-1:
        block = np.pad(block, ((w-1-start, 0), (0, 0)), constant_values=np.nan)
    return sliding_window_view(block, w, axis=0)


def _rolling(name, x, w, y=None):
    # Bound temporary arrays even at 120 days across the full A-share universe.
    out = np.full_like(x, np.nan)
    rows = max(1, 1_000_000 // (x.shape[1] * w))
    for i in range(0, len(x), rows):
        j = min(i + rows, len(x))
        gate = name.startswith("gate_")
        a = _windows(y if gate else x, i, j, w)
        now = a[..., -1]
        valid = np.isfinite(a)
        if name == "ts_corr":
            b = _windows(y, i, j, w)
            valid &= np.isfinite(b)
        n = valid.sum(-1)
        ok = (n >= min_periods(w)) & valid[..., -1]
        if gate:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(a, axis=-1)
            result = np.where(now > median if name == "gate_high" else now < median, x[i:j], 0.)
            ok &= np.isfinite(x[i:j])
        elif name == "ts_range_pos":
            lo = np.min(a, -1, where=valid, initial=np.inf)
            hi = np.max(a, -1, where=valid, initial=-np.inf)
            result = (now - lo) / (hi - lo) - .5
        elif name == "ts_rank":
            below = (a < now[..., None]).sum(-1)
            equal = (a == now[..., None]).sum(-1)
            result = (below + .5 * (equal - 1)) / (n - 1) - .5
        elif name == "ts_pos_frac":
            result = (a > 0).sum(-1) / n - .5
        elif name == "ts_decay_lin":
            weights = np.arange(1., w + 1) * valid
            result = np.nansum(a * weights, -1) / weights.sum(-1)
        else:
            mean = np.sum(a, -1, where=valid) / n
            if name == "ts_mean":
                result = mean
            else:
                da = np.where(valid, a - mean[..., None], 0.)
                ss = (da * da).sum(-1)
                if name == "ts_corr":
                    mb = np.sum(b, -1, where=valid) / n
                    db = np.where(valid, b - mb[..., None], 0.)
                    result = np.clip((da * db).sum(-1) / np.sqrt(ss * (db * db).sum(-1)), -1, 1)
                    ok &= ((a != now[..., None]) & valid).any(-1)
                    ok &= ((b != b[..., -1:]) & valid).any(-1)
                else:
                    std = np.sqrt(ss / (n - 1))
                    varying = ((a != now[..., None]) & valid).any(-1)
                    if name == "ts_std":
                        result = np.where(varying, std, 0.)
                    else:
                        ok &= varying & (std > 1e-12)
                        result = (now - mean) / std
        out[i:j] = np.where(ok, result, np.nan)
    return out


def _rankdata(a):
    """One-based midranks for a finite vector."""
    order = np.argsort(a, kind="stable")
    v = a[order]
    bounds = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    ranks = np.empty(len(v), float)
    ranks[order] = np.repeat((bounds[:-1] + bounds[1:] + 1) * .5, np.diff(bounds))
    return ranks


def _industry_residual(v, codes, counts):
    means = np.bincount(codes, weights=v) / np.maximum(counts, 1)
    return v - np.where(counts[codes] >= 2, means[codes], v.mean())


def _neutral(v, codes, exposures, i, mask):
    counts = np.bincount(codes)
    y = _industry_residual(v.astype(np.float64, copy=False), codes, counts)
    b = 0 if exposures is None else exposures.shape[2]
    if not b or len(y) <= b + 2:
        return y
    # FWL requires the same industry projection on both sides of the regression.
    x = exposures[i, mask, :].astype(np.float64)
    x[~np.isfinite(x)] = 0.
    for k in range(b):
        x[:, k] = _industry_residual(x[:, k], codes, counts)
    gram = x.T @ x + 1e-4 * np.eye(b)
    rhs = x.T @ y
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return y - x @ beta


def _cs(name, x, ctx):
    out = np.full(x.shape, np.nan, dtype=np.float64)
    neutral = name in ("cs_ind_neutral", "cs_barra_neutral")
    if neutral:
        _, groups = np.unique(ctx.industry_codes, return_inverse=True)
    for i, row in enumerate(x):
        mask = ctx.tradable_mask[i] & np.isfinite(row)
        v = row[mask]
        if len(v) < (1 if name == "cs_ind_neutral" else 3):
            continue
        if name == "cs_rank":
            result = (_rankdata(v) - 1) / (len(v) - 1) - .5
        elif neutral:
            exposures = ctx.barra_exposures if name == "cs_barra_neutral" else None
            result = _neutral(v, groups[mask], exposures, i, mask)
        else:
            result = v - v.mean()
            if name == "cs_zscore":
                std = v.std()
                if std <= 1e-12 or v.max() == v.min():
                    continue
                result = np.clip(result / std, -5, 5)
        out[i, mask] = result
    return out


def _apply(name, args, ctx):
    x, *rest = args
    if name.startswith("cs_"):
        return _cs(name, x, ctx)
    if name in ("ts_log_ret", "ts_delta"):
        w = rest[0]
        lag = np.full_like(x, np.nan)
        lag[w:] = x[:-w]
        if name == "ts_delta":
            return x - lag
        return np.where((x > 0) & (lag > 0), np.log(x / lag), np.nan)
    if name == "ts_ema_diff":
        return _ema(x, rest[0]) - _ema(x, rest[1])
    if name.startswith(("ts_", "gate_")):
        return _rolling(name, x, rest[-1], rest[0] if len(rest) == 2 else None)
    if name == "neg":
        return -x
    if name == "tanh_clip":
        return np.tanh(np.clip(x, -10, 10))
    if name == "signed_log1p":
        return np.sign(x) * np.log1p(np.abs(x))
    if name in ("pos_part", "neg_part"):
        return np.maximum(x if name == "pos_part" else -x, 0.)
    y = rest[0]
    if name in ("add_cs", "sub_cs"):
        a, b = _cs("cs_zscore", x, ctx), _cs("cs_zscore", y, ctx)
        return a + b if name == "add_cs" else a - b
    if name == "mul_mag":
        return x * y
    if name == "div_mag":
        return np.where(y >= 0, x / (y + 1e-8), np.nan)
    if name == "px_log_ratio":
        return np.where((x > 0) & (y > 0), np.log(x / y), np.nan)
    if name == "log_ratio":
        return np.where((x >= 0) & (y >= 0), np.log1p(x) - np.log1p(y), np.nan)
    if name == "agree_gate":
        return np.where(np.isfinite(x) & np.isfinite(y),
                        np.where(np.sign(x) == np.sign(y), x, 0.), np.nan)
    raise ValueError(name)


def eval_2d(name, args, context: EvalContext):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        out = _apply(name, args, context)
    out[~np.isfinite(out)] = np.nan
    return out
