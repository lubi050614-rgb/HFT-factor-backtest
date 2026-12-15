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


def ema_diff(x, w1, w2):
    return (x.ewm_mean(span=w1, adjust=False, ignore_nulls=True, min_samples=w1)
            - x.ewm_mean(span=w2, adjust=False, ignore_nulls=True, min_samples=w2))


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(ema_diff(finite(pl.col('wdi').cast(pl.Float64)), 10, 20))
    expr_1 = finite(trailing_rank(expr_0, 10))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_rank_1',
    mechanism='Use ts_rank(ts_ema_diff(wdi, 10, 20), 10) to measure book imbalance as a directional signal for predictive.',
    info_set='wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
