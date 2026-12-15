import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((zscore(finite(pl.col('wdi').cast(pl.Float64)), 200) + zscore(finite(pl.col('ofi_60s').cast(pl.Float64)), 200)))
    return part.select((expr_0).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_add_z_1',
    mechanism='Use add_z(wdi, ofi_60s, 200) to measure book imbalance, trade flow as a directional signal for predictive.',
    info_set='ofi_60s, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
