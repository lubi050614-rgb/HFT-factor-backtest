"""v3-R2: 300s passive absorption (arrival - trade) weighted by rv_300s."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    diff = (pl.col("order_arrival_60s") - pl.col("trade_imbalance_60s")).rolling_mean(window_size=100, min_samples=100)
    expr = diff * pl.col("rv_300s")
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="arrival_minus_trade_x_rv300",
    mechanism="300s passive-minus-aggressive flow divergence amplified by rv_300s; detects high-volatility liquidity absorption with larger expected reversion.",
    info_set="order_arrival_60s, trade_imbalance_60s, rv_300s",
    inspiration="v3-R2: high-vol regime weighting of passive absorption",
    compute=compute,
)
