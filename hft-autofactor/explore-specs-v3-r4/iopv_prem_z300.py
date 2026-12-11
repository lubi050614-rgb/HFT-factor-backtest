"""v3-R4 Synthetic IOPV: 300s rolling z-score of real-time Synthetic IOPV premium."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("iopv_premium")
    m = x.rolling_mean(window_size=W, min_samples=W)
    s = x.rolling_std(window_size=W, min_samples=W)
    expr = pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_prem_z300",
    mechanism="Stationary 300s z-score of 3s Synthetic IOPV premium; removes static prior-close NAV offset and isolates intraday ETF creation/redemption arbitrage dislocations.",
    info_set="iopv_premium",
    inspiration="v3-R4 Synthetic IOPV: intraday arbitrage premium reversion",
    compute=compute,
)
