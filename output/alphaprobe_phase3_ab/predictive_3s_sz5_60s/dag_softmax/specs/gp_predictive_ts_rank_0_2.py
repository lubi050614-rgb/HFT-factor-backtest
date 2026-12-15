import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def trailing_rank(x, w):
    if hasattr(x, "rolling_rank"):
        rank = x.rolling_rank(w)
    else:
        rank = x.rolling_map(lambda window: window.rank("average")[-1], w)
    return (rank - 1) / (w - 1) - 0.5


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((zscore(finite(pl.col('oir').cast(pl.Float64)), 400) + zscore(finite(pl.col('book_slope').cast(pl.Float64)), 400)))
    expr_1 = finite(trailing_rank(expr_0, 10))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_rank_0_2',
    mechanism='Use ts_rank(add_z(oir, book_slope, 400), 10) to measure book imbalance as a directional signal for predictive.',
    info_set='book_slope, oir',
    inspiration='Typed microstructure search',
    compute=compute,
)
