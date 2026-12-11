"""v3-R4 Synthetic IOPV: 15s smoothed 60s constituent basket lead-lag dislocation."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("iopv_lead_60s").rolling_mean(window_size=5, min_samples=5)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_lead_60s_sm",
    mechanism="15s smoothed 60s constituent-basket-minus-ETF return lead-lag (bps); captures ETF market-maker quote lag behind real-time constituent stock moves.",
    info_set="iopv_lead_60s",
    inspiration="v3-R4 Synthetic IOPV: constituent basket lead-lag (60s)",
    compute=compute,
)
