"""v3-R4 Synthetic IOPV: 300s basket lead-lag amplified by realized volatility."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    lead = pl.col("iopv_lead_300s").rolling_mean(window_size=10, min_samples=10)
    return part.select((lead * pl.col("rv_300s")).alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_lead300_x_rv300",
    mechanism="300s constituent-basket lead-lag weighted by rv_300s; concentrates fair-value arbitrage trades into high-volatility dislocations.",
    info_set="iopv_lead_300s, rv_300s",
    inspiration="v3-R4 Synthetic IOPV: high-vol basket lead-lag",
    compute=compute,
)
