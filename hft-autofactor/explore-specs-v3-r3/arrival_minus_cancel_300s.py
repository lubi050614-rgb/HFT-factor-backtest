"""v3-R3: Net passive liquidity commitment (order arrival minus signed cancel)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = (pl.col("order_arrival_60s") - pl.col("signed_cancel_imb_60s")).rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="arrival_minus_cancel_300s",
    mechanism="300s rolling mean of new-order arrival imbalance minus signed cancel imbalance; measures net committed passive book building (adds minus pulls).",
    info_set="order_arrival_60s, signed_cancel_imb_60s",
    inspiration="v3-R3 Stage 2: net passive liquidity commitment",
    compute=compute,
)
