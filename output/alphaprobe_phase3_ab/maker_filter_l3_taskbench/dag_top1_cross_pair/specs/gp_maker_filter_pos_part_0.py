import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def ema_diff(x, w1, w2):
    return (x.ewm_mean(span=w1, adjust=False, ignore_nulls=True, min_samples=w1)
            - x.ewm_mean(span=w2, adjust=False, ignore_nulls=True, min_samples=w2))


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(pl.when((finite(pl.col('cum_trade_vol').cast(pl.Float64)) >= 0) & (finite(pl.col('cancel_ratio_60s').cast(pl.Float64)) >= 0)).then(((finite(pl.col('cum_trade_vol').cast(pl.Float64)) + 1) / (finite(pl.col('cancel_ratio_60s').cast(pl.Float64)) + 1)).log()))
    expr_1 = finite(ema_diff(expr_0, 40, 100))
    expr_2 = finite((expr_1).clip(lower_bound=0))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_filter_pos_part_0',
    mechanism='Use pos_part(ts_ema_diff(log_ratio(cum_trade_vol, cancel_ratio_60s), 40, 100)) to measure cancel sweep, trade flow as a magnitude signal for maker_filter.',
    info_set='cancel_ratio_60s, cum_trade_vol',
    inspiration='Typed microstructure search',
    compute=compute,
)
