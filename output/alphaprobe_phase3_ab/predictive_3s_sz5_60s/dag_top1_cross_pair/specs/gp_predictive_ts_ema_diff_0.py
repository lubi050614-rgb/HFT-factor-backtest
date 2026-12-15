import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def ema_diff(x, w1, w2):
    return (x.ewm_mean(span=w1, adjust=False, ignore_nulls=True, min_samples=w1)
            - x.ewm_mean(span=w2, adjust=False, ignore_nulls=True, min_samples=w2))


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(zscore(finite(pl.col('wdi').cast(pl.Float64)), 20))
    expr_1 = finite((expr_0).clip(-10, 10).tanh())
    expr_2 = finite(ema_diff(expr_1, 5, 10))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_ema_diff_0',
    mechanism='Use ts_ema_diff(tanh_clip(ts_zscore(wdi, 20)), 5, 10) to measure book imbalance as a directional signal for predictive.',
    info_set='wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
