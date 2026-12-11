"""v3-R2: Full-book log reserve ratio amplified by 300s realized volatility."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    lr = ((tb + 1.0) / (ta + 1.0)).log().rolling_mean(window_size=100, min_samples=100)
    expr = lr * pl.col("rv_300s")
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="fullbook_logratio_x_rv300",
    mechanism="300s smoothed log full-book bid/ask reserve ratio weighted by rv_300s; concentrates deep-book signals into high-volatility regimes with larger 900s payoffs.",
    info_set="total_bid_vol, total_ask_vol, rv_300s",
    inspiration="v3-R2: high-vol regime amplification of deep-book reserve",
    compute=compute,
)
