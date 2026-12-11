"""v3-R3: 300s smoothed leave-one-out peer ETF market return."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("mkt_ret_300s").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mkt_ret_300s_persist",
    mechanism="300s rolling mean of peer-ETF market 300s return; tests systematic cross-market intraday momentum vs exhaustion spillover.",
    info_set="mkt_ret_300s",
    inspiration="v3-R3 Stage 2: cross-ETF market return spillover",
    compute=compute,
)
