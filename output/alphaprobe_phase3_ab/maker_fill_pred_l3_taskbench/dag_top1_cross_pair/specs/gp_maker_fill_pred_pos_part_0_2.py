import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(((finite(pl.col('large_trade_net_share_60s').cast(pl.Float64)) > 0).cast(pl.Float64).rolling_mean(200) - 0.5))
    expr_1 = finite((expr_0).clip(lower_bound=0))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_pos_part_0_2',
    mechanism='Use pos_part(ts_pos_frac(large_trade_net_share_60s, 200)) to measure trade flow as a magnitude signal for maker_fill_pred.',
    info_set='large_trade_net_share_60s',
    inspiration='Typed microstructure search',
    compute=compute,
)
