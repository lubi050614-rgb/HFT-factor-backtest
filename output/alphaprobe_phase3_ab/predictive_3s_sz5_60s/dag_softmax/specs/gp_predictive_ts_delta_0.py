import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('ofi_60s').cast(pl.Float64))).diff(400))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_delta_0',
    mechanism='Use ts_delta(ofi_60s, 400) to measure trade flow as a directional signal for predictive.',
    info_set='ofi_60s',
    inspiration='Typed microstructure search',
    compute=compute,
)
