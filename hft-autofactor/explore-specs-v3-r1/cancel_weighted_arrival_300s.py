"""v3-R1 Family B: Cancel-intensity weighted order arrival imbalance."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    cr = pl.col("cancel_ratio_60s")
    oa = pl.col("order_arrival_60s")
    expr = ((1.0 - cr) * oa).rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="cancel_weighted_arrival_300s",
    mechanism="300s mean of new-order arrival imbalance weighted by (1 - cancel_ratio_60s); discounts fleeting/spoofed quote bursts and isolates committed passive flow.",
    info_set="cancel_ratio_60s, order_arrival_60s",
    inspiration="v3-R1 Family B: cancel-adjusted committed order flow",
    compute=compute,
)
