"""v3-R3: Cross-ETF relative 300s return amplified by realized volatility."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("rel_ret_300s") * pl.col("rv_300s")
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="rel_ret_300s_x_rv300",
    mechanism="Cross-ETF 300s relative return weighted by rv_300s; concentrates relative-value reversion trades into high-volatility dislocations.",
    info_set="rel_ret_300s, rv_300s",
    inspiration="v3-R3 Stage 2: high-vol cross-ETF relative dislocation",
    compute=compute,
)
