import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def decay_lin(x, w):
    complete = x.is_not_null().cast(pl.Int32).rolling_sum(w) == w
    weights = list(range(1, w + 1))
    return pl.when(complete).then(x.fill_null(0.).rolling_mean(w, weights=weights))


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(zscore(finite(pl.col('wdi').cast(pl.Float64)), 40))
    expr_1 = finite(decay_lin(expr_0, 5))
    expr_2 = finite(zscore(expr_1, 400))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_ts_zscore_0',
    mechanism='Use ts_zscore(ts_decay_lin(ts_zscore(wdi, 40), 5), 400) to measure book imbalance as a directional signal for predictive.',
    info_set='wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
