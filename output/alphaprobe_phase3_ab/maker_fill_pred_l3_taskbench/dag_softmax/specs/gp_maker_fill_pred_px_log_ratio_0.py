import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('bid1_px').cast(pl.Float64)) > 0) & (finite(pl.col('last_px').cast(pl.Float64)) > 0)).then((finite(pl.col('bid1_px').cast(pl.Float64)) / finite(pl.col('last_px').cast(pl.Float64))).log()))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_px_log_ratio_0',
    mechanism='Use px_log_ratio(bid1_px, last_px) to measure price range as a directional signal for maker_fill_pred.',
    info_set='bid1_px, last_px',
    inspiration='Typed microstructure search',
    compute=compute,
)
