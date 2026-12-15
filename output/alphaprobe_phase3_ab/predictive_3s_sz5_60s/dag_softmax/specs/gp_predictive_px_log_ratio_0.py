import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('low_px').cast(pl.Float64)) > 0) & (finite(pl.col('mid_px').cast(pl.Float64)) > 0)).then((finite(pl.col('low_px').cast(pl.Float64)) / finite(pl.col('mid_px').cast(pl.Float64))).log()))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_px_log_ratio_0',
    mechanism='Use px_log_ratio(low_px, mid_px) to measure price range as a directional signal for predictive.',
    info_set='low_px, mid_px',
    inspiration='Typed microstructure search',
    compute=compute,
)
