"""Typed primitives. Each array and each rendered expression spans one sorted group."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import polars as pl

from .types import ColType


def _windows(x, w):
    # Left padding also handles a group shorter than its requested window.
    if not len(x):
        return np.empty((0, w), dtype=float)
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (w - 1, 0),
                                                          constant_values=np.nan), w)


def _lag(x, w):
    lagged = np.full_like(x, np.nan)
    lagged[w:] = x[:-w]
    return lagged


def _log_ret(x, w):
    before = _lag(x, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((x > 0) & (before > 0), np.log(x / before), np.nan)


def _range_pos(x, w):
    rows = _windows(x, w)
    low = rows.min(axis=1)
    width = rows.max(axis=1) - low
    return (x - low) / np.where(width > 0, width, np.nan) - 0.5


def _zscore(x, w):
    x = np.where(np.isfinite(x), x, np.nan)
    rows = _windows(x, w)
    std = rows.std(axis=1, ddof=1)
    valid = (std > 1e-12) & (rows.max(axis=1) > rows.min(axis=1))
    return (x - rows.mean(axis=1)) / np.where(valid, std, np.nan)


def _ema(x, w):
    result = np.full_like(x, np.nan)
    state = np.nan
    count = 0
    alpha = 2 / (w + 1)
    for i, value in enumerate(x):
        if np.isfinite(value):
            state = value if count == 0 else alpha * value + (1 - alpha) * state
            count += 1
            if count >= w:
                result[i] = state
    return result


def _ema_diff(x, w1, w2):
    if w1 == w2:
        raise ValueError("EMA spans must differ")
    return _ema(x, min(w1, w2)) - _ema(x, max(w1, w2))


def _rank(x, w):
    rows = _windows(x, w)
    last = x[:, None]
    rank = (rows < last).sum(axis=1) + ((rows == last).sum(axis=1) - 1) / 2
    return np.where(np.isfinite(rows).all(axis=1), rank / (w - 1) - 0.5, np.nan)


def _gate(a, b, w, low=False):
    b = np.where(np.isfinite(b), b, np.nan)
    median = np.median(_windows(b, w), axis=1)
    active = b < median if low else b > median
    return np.where(np.isfinite(a) & np.isfinite(median), np.where(active, a, 0), np.nan)


def _imbalance(a, b):
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
    out = np.full_like(a, np.nan)
    out[valid] = (a[valid] - b[valid]) / (a[valid] + b[valid] + 1e-8)
    return out


def _log_ratio(a, b, price=False):
    valid = np.isfinite(a) & np.isfinite(b)
    valid &= ((a > 0) & (b > 0)) if price else ((a >= 0) & (b >= 0))
    out = np.full_like(a, np.nan)
    offset = 0 if price else 1
    out[valid] = np.log((a[valid] + offset) / (b[valid] + offset))
    return out


def _sub_mag(a, b):
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
    out = np.full_like(a, np.nan)
    out[valid] = np.maximum(a[valid] - b[valid], 0)
    return out


def _soft_gate(a, b, w):
    z = _zscore(b, w).clip(-10, 10)
    return np.where(np.isfinite(a), a, np.nan) / (1 + np.exp(-z))


def _agree_gate(a, b):
    agree = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    return np.where(np.isfinite(a) & np.isfinite(b), np.where(agree, a, 0), np.nan)


def _pos_frac(x, w):
    positive = np.where(np.isfinite(x), x > 0, np.nan)
    return _windows(positive, w).mean(axis=1) - .5


def _decay_lin(x, w):
    weights = np.arange(1., w + 1)
    return _windows(np.where(np.isfinite(x), x, np.nan), w) @ (weights / weights.sum())


def _corr(a, b, w):
    x, y = _windows(a, w), _windows(b, w)
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    sx = np.sqrt((x * x).sum(axis=1))
    sy = np.sqrt((y * y).sum(axis=1))
    floor = 1e-12 * np.sqrt(w - 1)
    return (x * y).sum(axis=1) / np.where((sx > floor) & (sy > floor), sx * sy, np.nan)


# Compiled expressions use null for unavailable inputs and arithmetic overflow.
def finite(x):
    return pl.when(x.is_finite()).then(x)


# Named Polars helpers are copied into a spec only when referenced by its tree.
def price_return(x, w):
    before = x.shift(w)
    return pl.when((x > 0) & (before > 0)).then((x / before).log())


def range_position(x, w):
    low = x.rolling_min(w)
    width = x.rolling_max(w) - low
    return pl.when(width > 0).then((x - low) / width - 0.5)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def ema_diff(x, w1, w2):
    return (x.ewm_mean(span=w1, adjust=False, ignore_nulls=True, min_samples=w1)
            - x.ewm_mean(span=w2, adjust=False, ignore_nulls=True, min_samples=w2))


def trailing_rank(x, w):
    if hasattr(x, "rolling_rank"):
        rank = x.rolling_rank(w)
    else:
        rank = x.rolling_map(lambda window: window.rank("average")[-1], w)
    return (rank - 1) / (w - 1) - 0.5


def gate(a, b, w, low=False):
    median = b.rolling_median(w)
    active = b < median if low else b > median
    return pl.when(a.is_not_null() & median.is_not_null()).then(
        pl.when(active).then(a).otherwise(0.0))


def decay_lin(x, w):
    complete = x.is_not_null().cast(pl.Int32).rolling_sum(w) == w
    weights = list(range(1, w + 1))
    return pl.when(complete).then(x.fill_null(0.).rolling_mean(w, weights=weights))


def signed_log(x):
    return x.sign() * x.abs().log1p()


def correlation(a, b, w):
    # Center each window before multiplying, including for nearly constant inputs.
    return pl.map_batches([a, b], lambda pair: pl.Series(
        _corr(pair[0].to_numpy(), pair[1].to_numpy(), w)), return_dtype=pl.Float64).fill_nan(None)


@dataclass(frozen=True)
class Operator:
    name: str
    arg_types: tuple
    return_type: ColType
    eval_np: Callable
    template: str
    helpers: tuple = ()

    def to_polars_code(self, *args):
        return self.template.format(*args)


D, M, P, W = ColType.DIR, ColType.MAG, ColType.PX, ColType.WIN
DM = frozenset((D, M))
OPERATORS = {op.name: op for op in (
    Operator("ts_log_ret", (P, W), D, _log_ret, "price_return({}, {})", (price_return,)),
    Operator("ts_range_pos", (P, W), D, _range_pos, "range_position({}, {})", (range_position,)),
    Operator("ts_zscore", (frozenset((P, D)), W), D, _zscore, "zscore({}, {})", (zscore,)),
    Operator("ts_mean", (D, W), D, lambda x, w: _windows(x, w).mean(axis=1),
             "({}).rolling_mean({})"),
    Operator("ts_delta", (DM, W), D, lambda x, w: x - _lag(x, w), "({}).diff({})"),
    Operator("ts_ema_diff", (D, W, W), D, _ema_diff, "ema_diff({}, {}, {})", (ema_diff,)),
    Operator("ts_rank", (DM, W), D, _rank, "trailing_rank({}, {})", (trailing_rank,)),
    Operator("tanh_clip", (D,), D, lambda x: np.tanh(np.clip(x, -10, 10)),
             "({}).clip(-10, 10).tanh()"),
    Operator("signed_log1p", (D,), D, lambda x: np.sign(x) * np.log1p(np.abs(x)),
             "signed_log({})", (signed_log,)),
    Operator("pos_part", (D,), M, lambda x: np.maximum(x, 0), "({}).clip(lower_bound=0)"),
    Operator("neg_part", (D,), M, lambda x: np.maximum(-x, 0), "(-({})).clip(lower_bound=0)"),
    Operator("sub_z", (D, D, W), D, lambda a, b, w: _zscore(a, w) - _zscore(b, w),
             "(zscore({0}, {2}) - zscore({1}, {2}))", (zscore,)),
    Operator("mul_mag", (D, M), D, np.multiply, "({} * {})"),
    Operator("div_mag", (D, M), D, lambda a, b: a / (np.where(b >= 0, b, np.nan) + 1e-8),
             "pl.when(({1}) >= 0).then(({0}) / (({1}) + 1e-8))"),
    Operator("gate_high", (D, M, W), D, _gate, "gate({}, {}, {})", (gate,)),
    Operator("ts_corr", (D, D, W), D, _corr, "correlation({}, {}, {})",
             (_windows, _corr, correlation)),
    Operator("imbalance", (M, M), D, _imbalance,
             "pl.when(({0} >= 0) & ({1} >= 0)).then(({0} - {1}) / ({0} + {1} + 1e-8))"),
    Operator("log_ratio", (M, M), D, _log_ratio,
             "pl.when(({0} >= 0) & ({1} >= 0)).then((({0} + 1) / ({1} + 1)).log())"),
    Operator("sub_mag", (M, M), M, _sub_mag,
             "pl.when(({0} >= 0) & ({1} >= 0)).then(({0} - {1}).clip(lower_bound=0))"),
    Operator("px_log_ratio", (P, P), D, lambda a, b: _log_ratio(a, b, price=True),
             "pl.when(({0} > 0) & ({1} > 0)).then(({0} / {1}).log())"),
    Operator("gate_low", (D, M, W), D, lambda a, b, w: _gate(a, b, w, low=True),
             "gate({}, {}, {}, low=True)", (gate,)),
    Operator("soft_gate", (D, M, W), D, _soft_gate,
             "({0} / (1 + (-zscore({1}, {2}).clip(-10, 10)).exp()))", (zscore,)),
    Operator("add_z", (D, D, W), D, lambda a, b, w: _zscore(a, w) + _zscore(b, w),
             "(zscore({0}, {2}) + zscore({1}, {2}))", (zscore,)),
    Operator("agree_gate", (D, D), D, _agree_gate,
             "pl.when({0}.is_not_null() & {1}.is_not_null()).then("
             "pl.when((({0} > 0) & ({1} > 0)) | (({0} < 0) & ({1} < 0))).then({0}).otherwise(0.0))"),
    Operator("ts_pos_frac", (D, W), D, _pos_frac,
             "(({} > 0).cast(pl.Float64).rolling_mean({}) - 0.5)"),
    Operator("ts_decay_lin", (D, W), D, _decay_lin, "decay_lin({}, {})", (decay_lin,)),
)}
