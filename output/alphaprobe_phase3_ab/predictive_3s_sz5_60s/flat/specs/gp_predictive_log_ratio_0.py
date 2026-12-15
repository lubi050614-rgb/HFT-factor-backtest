import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('depth_ask5').cast(pl.Float64)) >= 0) & (finite(pl.col('cancel_ratio_60s').cast(pl.Float64)) >= 0)).then(((finite(pl.col('depth_ask5').cast(pl.Float64)) + 1) / (finite(pl.col('cancel_ratio_60s').cast(pl.Float64)) + 1)).log()))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_log_ratio_0',
    mechanism='Use log_ratio(depth_ask5, cancel_ratio_60s) to measure book imbalance, cancel sweep as a directional signal for predictive.',
    info_set='cancel_ratio_60s, depth_ask5',
    inspiration='Typed microstructure search',
    compute=compute,
)
