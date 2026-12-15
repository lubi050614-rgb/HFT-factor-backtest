import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    return part.select((finite(pl.col('depth_ask5').cast(pl.Float64))).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_depth_ask5_1',
    mechanism='Use depth_ask5 to measure book imbalance as a magnitude signal for maker_fill_pred.',
    info_set='depth_ask5',
    inspiration='Typed microstructure search',
    compute=compute,
)
