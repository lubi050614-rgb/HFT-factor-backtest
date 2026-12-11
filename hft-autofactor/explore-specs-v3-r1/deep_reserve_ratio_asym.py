"""v3-R1 Family A: Log ratio of deep-to-top5 reserve asymmetry (bid vs ask)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    bid_r = ((tb + 1.0) / (db + 1.0)).log()
    ask_r = ((ta + 1.0) / (da + 1.0)).log()
    expr = (bid_r - ask_r).rolling_mean(window_size=20, min_samples=20)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="deep_reserve_ratio_asym",
    mechanism="60s smoothed log asymmetry of deep-to-top5 reserve ratio on bid vs ask; identifies where patient liquidity sits behind the top 5 levels.",
    info_set="total_bid_vol, total_ask_vol, depth_bid5, depth_ask5",
    inspiration="v3-R1 Family A: deep liquidity concentration asymmetry",
    compute=compute,
)
