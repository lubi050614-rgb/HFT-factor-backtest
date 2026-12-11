"""v3-R1 Family D: Stationary 300s rolling price range position."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("mid_px")
    hi = x.rolling_max(window_size=W, min_samples=W)
    lo = x.rolling_min(window_size=W, min_samples=W)
    expr = pl.when((hi - lo) > 0).then((x - lo) / (hi - lo) - 0.5).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mid_range_pos_300s",
    mechanism="Position of current mid price inside its trailing 5-minute high-low channel, centered at 0; stationary alternative to full-day range position.",
    info_set="mid_px",
    inspiration="v3-R1 Family D: stationary rolling channel position",
    compute=compute,
)
