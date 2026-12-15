import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def price_return(x, w):
    before = x.shift(w)
    return pl.when((x > 0) & (before > 0)).then((x / before).log())


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(price_return(finite(pl.col('bid1_px').cast(pl.Float64)), 400))
    expr_1 = finite((zscore(finite(pl.col('wdi').cast(pl.Float64)), 200) + zscore(expr_0, 200)))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_add_z_0',
    mechanism='Use add_z(wdi, ts_log_ret(bid1_px, 400), 200) to measure book imbalance, price range as a directional signal for predictive.',
    info_set='bid1_px, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
