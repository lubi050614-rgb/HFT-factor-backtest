"""v3-R1 Family B: Passive order arrival minus aggressive trade imbalance (absorption)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    diff = pl.col("order_arrival_60s") - pl.col("trade_imbalance_60s")
    expr = diff.rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="arrival_minus_trade_300s",
    mechanism="300s mean divergence between passive limit-order arrival imbalance and aggressive trade imbalance; detects passive liquidity absorption against aggressive order flow.",
    info_set="order_arrival_60s, trade_imbalance_60s",
    inspiration="v3-R1 Family B: passive vs aggressive flow divergence",
    compute=compute,
)
