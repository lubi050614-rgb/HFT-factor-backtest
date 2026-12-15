import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def gate(a, b, w, low=False):
    median = b.rolling_median(w)
    active = b < median if low else b > median
    return pl.when(a.is_not_null() & median.is_not_null()).then(
        pl.when(active).then(a).otherwise(0.0))


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite(gate(finite(pl.col('wdi').cast(pl.Float64)), finite(pl.col('depth_ask5').cast(pl.Float64)), 200, low=True))
    expr_1 = finite((finite(pl.col('wdi').cast(pl.Float64))).clip(lower_bound=0))
    expr_2 = finite(gate(expr_0, expr_1, 200))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_gate_high_1',
    mechanism='Use gate_high(gate_low(wdi, depth_ask5, 200), pos_part(wdi), 200) to measure book imbalance as a directional signal for predictive.',
    info_set='depth_ask5, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
