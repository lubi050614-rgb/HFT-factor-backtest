import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('microprice_dev').cast(pl.Float64))).rolling_mean(200))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_mean_1',
    mechanism='Use ts_mean(microprice_dev, 200) to measure book imbalance as a directional signal for maker_fill_pred.',
    info_set='microprice_dev',
    inspiration='Typed microstructure search',
    compute=compute,
)
