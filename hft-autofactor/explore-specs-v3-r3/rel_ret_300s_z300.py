"""v3-R3: 300s rolling z-score of cross-ETF relative 300s return."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("rel_ret_300s")
    m = x.rolling_mean(window_size=W, min_samples=W)
    s = x.rolling_std(window_size=W, min_samples=W)
    expr = pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="rel_ret_300s_z300",
    mechanism="Stationary 300s z-score of this ETF's 300s return minus leave-one-out peer ETF market return; captures cross-ETF relative catch-up and dislocation reversion.",
    info_set="rel_ret_300s",
    inspiration="v3-R3 Stage 2: cross-ETF relative return dislocation",
    compute=compute,
)
