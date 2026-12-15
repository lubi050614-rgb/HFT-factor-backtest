import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def trailing_rank(x, w):
    if hasattr(x, "rolling_rank"):
        rank = x.rolling_rank(w)
    else:
        rank = x.rolling_map(lambda window: window.rank("average")[-1], w)
    return (rank - 1) / (w - 1) - 0.5


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(((finite(pl.col('large_trade_net_share_60s').cast(pl.Float64)) > 0).cast(pl.Float64).rolling_mean(400) - 0.5))
    expr_1 = finite((expr_0).clip(lower_bound=0))
    expr_2 = finite(trailing_rank(expr_1, 200))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_rank_1_2',
    mechanism='Use ts_rank(pos_part(ts_pos_frac(large_trade_net_share_60s, 400)), 200) to measure trade flow as a directional signal for maker_fill_pred.',
    info_set='large_trade_net_share_60s',
    inspiration='Typed microstructure search',
    compute=compute,
)
