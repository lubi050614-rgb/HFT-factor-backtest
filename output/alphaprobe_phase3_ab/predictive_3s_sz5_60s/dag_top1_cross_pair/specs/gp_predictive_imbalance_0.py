import polars as pl
from hft_autofactor.explore.registry import explore_prototype


def finite(x):
    return pl.when(x.is_finite()).then(x)


def zscore(x, w):
    std = x.rolling_std(w, ddof=1)
    return pl.when((std > 1e-12) & (x.rolling_max(w) > x.rolling_min(w))).then(
        (x - x.rolling_mean(w)) / std)


def compute(part: pl.DataFrame) -> pl.Series:
    expr_0 = finite((zscore(finite(pl.col('book_slope').cast(pl.Float64)), 200) - zscore(finite(pl.col('wdi').cast(pl.Float64)), 200)))
    expr_1 = finite((-(expr_0)).clip(lower_bound=0))
    expr_2 = finite(pl.when((finite(pl.col('book_event_intensity_60s').cast(pl.Float64)) >= 0) & (expr_1 >= 0)).then((finite(pl.col('book_event_intensity_60s').cast(pl.Float64)) - expr_1) / (finite(pl.col('book_event_intensity_60s').cast(pl.Float64)) + expr_1 + 1e-8)))
    return part.select((expr_2).alias('value')).to_series()


PROTOTYPE = explore_prototype(
    name='gp_predictive_imbalance_0',
    mechanism='Use imbalance(book_event_intensity_60s, neg_part(sub_z(book_slope, wdi, 200))) to measure book imbalance, vol liq as a directional signal for predictive.',
    info_set='book_event_intensity_60s, book_slope, wdi',
    inspiration='Typed microstructure search',
    compute=compute,
)
