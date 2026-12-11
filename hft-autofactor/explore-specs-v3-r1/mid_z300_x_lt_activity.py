"""v3-R1 Family D: Stationary 300s mid stretch weighted by institutional block share."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("mid_px")
    m = x.rolling_mean(window_size=W, min_samples=W)
    s = x.rolling_std(window_size=W, min_samples=W)
    z = pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    w = 1.0 + pl.col("large_trade_share_60s").fill_null(0.0)
    return part.select((z * w).alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mid_z300_x_lt_activity",
    mechanism="Stationary 5-minute mid z-score weighted by (1 + large_trade_share_60s); amplifies local stretch when institutional block prints are active (non-directional weight only).",
    info_set="mid_px, large_trade_share_60s",
    inspiration="v3-R1 Family D: block-participation weighted local stretch",
    compute=compute,
)
