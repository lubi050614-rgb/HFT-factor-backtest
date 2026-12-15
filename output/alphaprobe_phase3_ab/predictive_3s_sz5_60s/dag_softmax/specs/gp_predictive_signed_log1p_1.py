import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def signed_log(x):
    return x.sign() * x.abs().log1p()


def ema_diff(x, w1, w2):
    return (x.ewm_mean(span=w1, adjust=False, ignore_nulls=True, min_samples=w1)
            - x.ewm_mean(span=w2, adjust=False, ignore_nulls=True, min_samples=w2))


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(ema_diff(finite(pl.col('microprice_dev').cast(pl.Float64)), 10, 20))
    expr_1 = finite(signed_log(expr_0))
    return part.select((expr_1).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_signed_log1p_1',
    mechanism='Use signed_log1p(ts_ema_diff(microprice_dev, 10, 20)) to measure book imbalance as a directional signal for predictive.',
    info_set='microprice_dev',
    inspiration='Typed microstructure search',
    compute=compute,
)
