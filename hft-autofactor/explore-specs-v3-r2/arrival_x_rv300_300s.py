"""v3-R2: 300s persistent order arrival amplified by realized volatility."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    oa = pl.col("order_arrival_60s").rolling_mean(window_size=100, min_samples=100)
    expr = oa * pl.col("rv_300s")
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="arrival_x_rv300_300s",
    mechanism="300s persistent passive order arrival imbalance multiplied by rv_300s; concentrates entry into high-volatility periods where directional edge clears costs.",
    info_set="order_arrival_60s, rv_300s",
    inspiration="v3-R2: high-vol regime weighting of Pillar 2 order arrival",
    compute=compute,
)
