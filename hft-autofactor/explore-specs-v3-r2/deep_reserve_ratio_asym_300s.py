"""v3-R2: 300s smoothed log deep-to-top5 reserve asymmetry."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    raw = ((tb + 1.0) / (db + 1.0)).log() - ((ta + 1.0) / (da + 1.0)).log()
    expr = raw.rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="deep_reserve_ratio_asym_300s",
    mechanism="300s smoothed log asymmetry of deep-to-top5 reserve ratio; slower institutional liquidity horizon matching 900s forward returns.",
    info_set="total_bid_vol, total_ask_vol, depth_bid5, depth_ask5",
    inspiration="v3-R2: slower smoothing of R1 champion deep_reserve_ratio_asym",
    compute=compute,
)
