"""v3-R1 Family D: Stationary 300s rolling z-score of mid price."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("mid_px")
    m = x.rolling_mean(window_size=W, min_samples=W)
    s = x.rolling_std(window_size=W, min_samples=W)
    expr = pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mid_zscore_300s",
    mechanism="Stationary 5-minute rolling z-score of mid price; avoids full-day random-walk peak bias of dev_from_open_bps while capturing local intraday stretch.",
    info_set="mid_px",
    inspiration="v3-R1 Family D: stationary local mean-reversion",
    compute=compute,
)
