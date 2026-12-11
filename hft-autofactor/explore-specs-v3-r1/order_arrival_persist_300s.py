"""v3-R1 Family B: 300s persistent passive order arrival imbalance."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("order_arrival_60s").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="order_arrival_persist_300s",
    mechanism="5-minute rolling mean of signed new limit-order arrival imbalance; captures sustained passive institutional quoting pressure newly available on SSE+SZSE.",
    info_set="order_arrival_60s",
    inspiration="v3-R1 Family B: newly unlocked SSE+SZSE order arrival",
    compute=compute,
)
