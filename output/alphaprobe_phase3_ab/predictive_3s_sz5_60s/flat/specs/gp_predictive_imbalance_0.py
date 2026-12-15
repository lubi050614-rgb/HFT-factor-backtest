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
    expr_0 = finite(trailing_rank(finite(pl.col('wdi').cast(pl.Float64)), 10))
    expr_1 = finite((-(expr_0)).clip(lower_bound=0))
    expr_2 = finite(pl.when((finite(pl.col('avg_trade_size_60s').cast(pl.Float64)) >= 0) & (expr_1 >= 0)).then((finite(pl.col('avg_trade_size_60s').cast(pl.Float64)) - expr_1) / (finite(pl.col('avg_trade_size_60s').cast(pl.Float64)) + expr_1 + 1e-8)))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_imbalance_0',
    mechanism='Use imbalance(avg_trade_size_60s, neg_part(ts_rank(wdi, 10))) to measure book imbalance, trade flow as a directional signal for predictive.',
    info_set='avg_trade_size_60s, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
