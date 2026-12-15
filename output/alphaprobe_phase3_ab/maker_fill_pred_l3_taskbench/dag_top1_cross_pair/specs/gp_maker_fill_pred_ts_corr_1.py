import numpy as np
import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def _windows(x, w):
    # Left padding also handles a group shorter than its requested window.
    if not len(x):
        return np.empty((0, w), dtype=float)
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (w - 1, 0),
                                                          constant_values=np.nan), w)


def _corr(a, b, w):
    x, y = _windows(a, w), _windows(b, w)
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    sx = np.sqrt((x * x).sum(axis=1))
    sy = np.sqrt((y * y).sum(axis=1))
    floor = 1e-12 * np.sqrt(w - 1)
    return (x * y).sum(axis=1) / np.where((sx > floor) & (sy > floor), sx * sy, np.nan)


def correlation(a, b, w):
    # Center each window before multiplying, including for nearly constant inputs.
    return pl.map_batches([a, b], lambda pair: pl.Series(
        _corr(pair[0].to_numpy(), pair[1].to_numpy(), w)), return_dtype=pl.Float64).fill_nan(None)


def trailing_rank(x, w):
    if hasattr(x, "rolling_rank"):
        rank = x.rolling_rank(w)
    else:
        rank = x.rolling_map(lambda window: window.rank("average")[-1], w)
    return (rank - 1) / (w - 1) - 0.5


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(trailing_rank(finite(pl.col('book_slope').cast(pl.Float64)), 10))
    expr_1 = finite(correlation(expr_0, finite(pl.col('book_slope').cast(pl.Float64)), 40))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_corr_1',
    mechanism='Use ts_corr(ts_rank(book_slope, 10), book_slope, 40) to measure book imbalance as a directional signal for maker_fill_pred.',
    info_set='book_slope',
    inspiration='Typed microstructure search',
    compute=compute,
)
