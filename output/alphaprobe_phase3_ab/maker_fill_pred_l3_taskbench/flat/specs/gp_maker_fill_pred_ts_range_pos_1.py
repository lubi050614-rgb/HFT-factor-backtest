import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def range_position(x, w):
    low = x.rolling_min(w)
    width = x.rolling_max(w) - low
    return pl.when(width > 0).then((x - low) / width - 0.5)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(range_position(finite(pl.col('bid1_px').cast(pl.Float64)), 400))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_range_pos_1',
    mechanism='Use ts_range_pos(bid1_px, 400) to measure price range as a directional signal for maker_fill_pred.',
    info_set='bid1_px',
    inspiration='Typed microstructure search',
    compute=compute,
)
