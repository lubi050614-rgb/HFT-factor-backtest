"""v3-R1 Family A: 300s change in smoothed full-book reserve imbalance."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100  # 300s

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    fbi = pl.when((tb + ta) > 0).then((tb - ta) / (tb + ta)).otherwise(pl.lit(None, dtype=pl.Float64))
    sm = fbi.rolling_mean(window_size=20, min_samples=20)
    expr = sm - sm.shift(W)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="deep_book_imb_delta300",
    mechanism="5-minute change in 60s-smoothed full-book order reserve imbalance; measures slow institutional inventory build-up in deep book levels.",
    info_set="total_bid_vol, total_ask_vol",
    inspiration="v3-R1 Family A: slow deep-book reserve flow",
    compute=compute,
)
