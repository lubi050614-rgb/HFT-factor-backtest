import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def range_position(x, w):
    low = x.rolling_min(w)
    width = x.rolling_max(w) - low
    return pl.when(width > 0).then((x - low) / width - 0.5)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(range_position(finite(pl.col('bid1_px').cast(pl.Float64)), 200))
    expr_1 = finite((zscore(finite(pl.col('wdi').cast(pl.Float64)), 400) + zscore(expr_0, 400)))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_add_z_1',
    mechanism='Use add_z(wdi, ts_range_pos(bid1_px, 200), 400) to measure book imbalance, price range as a directional signal for predictive.',
    info_set='bid1_px, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
