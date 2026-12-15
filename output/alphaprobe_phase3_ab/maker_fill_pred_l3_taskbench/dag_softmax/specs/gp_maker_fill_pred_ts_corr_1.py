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


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('buy_vol_60s').cast(pl.Float64)) >= 0) & (finite(pl.col('cum_trade_vol').cast(pl.Float64)) >= 0)).then((finite(pl.col('buy_vol_60s').cast(pl.Float64)) - finite(pl.col('cum_trade_vol').cast(pl.Float64))).clip(lower_bound=0)))
    expr_1 = finite((finite(pl.col('book_slope').cast(pl.Float64))).clip(lower_bound=0))
    expr_2 = finite(pl.when((expr_0 >= 0) & (expr_1 >= 0)).then((expr_0 - expr_1) / (expr_0 + expr_1 + 1e-8)))
    expr_3 = finite(correlation(expr_2, finite(pl.col('book_slope').cast(pl.Float64)), 10))
    return part.select((expr_3).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_corr_1',
    mechanism='Use ts_corr(imbalance(sub_mag(buy_vol_60s, cum_trade_vol), pos_part(book_slope)), book_slope, 10) to measure book imbalance, trade flow as a directional signal for maker_fill_pred.',
    info_set='book_slope, buy_vol_60s, cum_trade_vol',
    inspiration='Typed microstructure search',
    compute=compute,
)
