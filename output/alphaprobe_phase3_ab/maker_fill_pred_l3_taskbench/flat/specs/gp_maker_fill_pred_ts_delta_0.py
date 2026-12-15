import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('book_slope').cast(pl.Float64))).diff(400))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_delta_0',
    mechanism='Use ts_delta(book_slope, 400) to measure book imbalance as a directional signal for maker_fill_pred.',
    info_set='book_slope',
    inspiration='Typed microstructure search',
    compute=compute,
)
