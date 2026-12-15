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
    expr_0 = finite(trailing_rank(finite(pl.col('rv_60s').cast(pl.Float64)), 200))
    expr_1 = finite((expr_0).clip(lower_bound=0))
    expr_2 = finite(trailing_rank(expr_1, 5))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_rank_1',
    mechanism='Use ts_rank(pos_part(ts_rank(rv_60s, 200)), 5) to measure vol liq as a directional signal for maker_fill_pred.',
    info_set='rv_60s',
    inspiration='Typed microstructure search',
    compute=compute,
)
