import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('bid1_px').cast(pl.Float64)) > 0) & (finite(pl.col('ask1_px').cast(pl.Float64)) > 0)).then((finite(pl.col('bid1_px').cast(pl.Float64)) / finite(pl.col('ask1_px').cast(pl.Float64))).log()))
    expr_1 = finite((expr_0 * finite(pl.col('ask1_qty').cast(pl.Float64))))
    expr_2 = finite((expr_1).clip(-10, 10).tanh())
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_tanh_clip_0',
    mechanism='Use tanh_clip(mul_mag(px_log_ratio(bid1_px, ask1_px), ask1_qty)) to measure book imbalance, price range as a directional signal for maker_fill_pred.',
    info_set='ask1_px, ask1_qty, bid1_px',
    inspiration='Typed microstructure search',
    compute=compute,
)
