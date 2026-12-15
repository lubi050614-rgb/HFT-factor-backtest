import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('wdi').cast(pl.Float64))).diff(40))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_delta_1_2',
    mechanism='Use ts_delta(wdi, 40) to measure book imbalance as a directional signal for predictive.',
    info_set='wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
