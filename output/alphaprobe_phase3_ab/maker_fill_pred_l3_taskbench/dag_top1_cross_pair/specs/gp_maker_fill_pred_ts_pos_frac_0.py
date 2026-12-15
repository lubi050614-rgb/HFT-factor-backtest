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
    expr_0 = finite((-(finite(pl.col('microprice_dev').cast(pl.Float64)))).clip(lower_bound=0))
    expr_1 = finite(trailing_rank(expr_0, 10))
    expr_2 = finite(((expr_1 > 0).cast(pl.Float64).rolling_mean(100) - 0.5))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_maker_fill_pred_ts_pos_frac_0',
    mechanism='Use ts_pos_frac(ts_rank(neg_part(microprice_dev), 10), 100) to measure book imbalance as a directional signal for maker_fill_pred.',
    info_set='microprice_dev',
    inspiration='Typed microstructure search',
    compute=compute,
)
