import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def price_return(x, w):
    before = x.shift(w)
    return pl.when((x > 0) & (before > 0)).then((x / before).log())


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(price_return(finite(pl.col('last_px').cast(pl.Float64)), 40))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_log_ret_0',
    mechanism='Use ts_log_ret(last_px, 40) to measure price range as a directional signal for maker_fill_pred.',
    info_set='last_px',
    inspiration='Typed microstructure search',
    compute=compute,
)
