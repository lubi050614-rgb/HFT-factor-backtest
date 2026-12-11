"""v3-R2: 600s committed passive order arrival (cancel-discounted)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = ((1.0 - pl.col("cancel_ratio_60s")) * pl.col("order_arrival_60s")).rolling_mean(window_size=200, min_samples=200)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="cancel_adj_arrival_600s",
    mechanism="10-minute rolling mean of cancel-discounted passive order arrival imbalance; aligns horizon with 900s forward returns.",
    info_set="cancel_ratio_60s, order_arrival_60s",
    inspiration="v3-R2: 600s horizon match for R1 Pillar 2 cancel_weighted_arrival",
    compute=compute,
)
