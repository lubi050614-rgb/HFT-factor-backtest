"""v3-R4 Synthetic IOPV: 30s smoothed 300s constituent basket lead-lag dislocation."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("iopv_lead_300s").rolling_mean(window_size=10, min_samples=10)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_lead_300s_sm",
    mechanism="30s smoothed 300s constituent-basket-minus-ETF return dislocation (bps); captures persistent fair-value catch-up over 1-15 minute horizons.",
    info_set="iopv_lead_300s",
    inspiration="v3-R4 Synthetic IOPV: constituent basket lead-lag (300s)",
    compute=compute,
)
