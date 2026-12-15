import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('cancel_ratio_60s').cast(pl.Float64))).diff(200))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_delta_0_2',
    mechanism='Use ts_delta(cancel_ratio_60s, 200) to measure cancel sweep as a directional signal for maker_fill_pred.',
    info_set='cancel_ratio_60s',
    inspiration='Typed microstructure search',
    compute=compute,
)
