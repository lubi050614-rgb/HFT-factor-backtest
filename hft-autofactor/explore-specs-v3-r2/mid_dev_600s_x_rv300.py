"""v3-R2: 600s stationary mid z-score weighted by rv_300s."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 200

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("mid_px")
    m = x.rolling_mean(window_size=W, min_samples=W)
    s = x.rolling_std(window_size=W, min_samples=W)
    z = pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select((z * pl.col("rv_300s")).alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mid_dev_600s_x_rv300",
    mechanism="Stationary 10-minute mid-price z-score amplified by rv_300s; concentrates mean-reversion entries into high-volatility stretches.",
    info_set="mid_px, rv_300s",
    inspiration="v3-R2: high-vol regime weighting of stationary 600s stretch",
    compute=compute,
)
