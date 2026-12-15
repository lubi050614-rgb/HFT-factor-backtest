import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((finite(pl.col('ofi_60s').cast(pl.Float64))).rolling_mean(20))
    expr_1 = finite((expr_0 * finite(pl.col('avg_trade_size_60s').cast(pl.Float64))))
    expr_2 = finite(pl.when(finite(pl.col('wdi').cast(pl.Float64)).is_not_null() & expr_1.is_not_null()).then(pl.when(((finite(pl.col('wdi').cast(pl.Float64)) > 0) & (expr_1 > 0)) | ((finite(pl.col('wdi').cast(pl.Float64)) < 0) & (expr_1 < 0))).then(finite(pl.col('wdi').cast(pl.Float64))).otherwise(0.0)))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_agree_gate_1',
    mechanism='Use agree_gate(wdi, mul_mag(ts_mean(ofi_60s, 20), avg_trade_size_60s)) to measure book imbalance, trade flow as a directional signal for predictive.',
    info_set='avg_trade_size_60s, ofi_60s, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
