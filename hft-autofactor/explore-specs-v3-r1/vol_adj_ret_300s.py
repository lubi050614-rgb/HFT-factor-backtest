"""v3-R1 Family C: Volatility-normalized 300s log-mid return."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    ret = (pl.col("mid_px") / pl.col("mid_px").shift(100)).log()
    expr = ret / (pl.col("rv_300s") + 1e-4)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="vol_adj_ret_300s",
    mechanism="300s log-mid return normalized by trailing 300s realized volatility; stationary intraday risk-adjusted return measuring trend exhaustion vs continuation.",
    info_set="mid_px, rv_300s",
    inspiration="v3-R1 Family C: stationary volatility-adjusted return",
    compute=compute,
)
