"""v3-R2: 300s rolling z-score of deep-to-top5 reserve asymmetry."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    raw = ((tb + 1.0) / (db + 1.0)).log() - ((ta + 1.0) / (da + 1.0)).log()
    m = raw.rolling_mean(window_size=W, min_samples=W)
    s = raw.rolling_std(window_size=W, min_samples=W)
    expr = pl.when(s.is_not_null() & (s > 0)).then((raw - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="deep_reserve_z300_asym",
    mechanism="Stationary 300s z-score of deep-to-top5 reserve asymmetry; isolates sharp intraday shifts in hidden institutional liquidity.",
    info_set="total_bid_vol, total_ask_vol, depth_bid5, depth_ask5",
    inspiration="v3-R2: stationary z-score of R1 champion deep_reserve_ratio_asym",
    compute=compute,
)
