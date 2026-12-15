import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(zscore(finite(pl.col('book_slope').cast(pl.Float64)), 200))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_zscore_0',
    mechanism='Use ts_zscore(book_slope, 200) to measure book imbalance as a directional signal for maker_fill_pred.',
    info_set='book_slope',
    inspiration='Typed microstructure search',
    compute=compute,
)
