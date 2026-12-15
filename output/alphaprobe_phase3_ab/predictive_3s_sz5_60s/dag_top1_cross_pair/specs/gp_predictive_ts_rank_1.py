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


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(trailing_rank(finite(pl.col('depth_ask5').cast(pl.Float64)), 20))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_rank_1',
    mechanism='Use ts_rank(depth_ask5, 20) to measure book imbalance as a directional signal for predictive.',
    info_set='depth_ask5',
    inspiration='Typed microstructure search',
    compute=compute,
)
