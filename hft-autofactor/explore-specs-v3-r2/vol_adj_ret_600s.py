"""v3-R2: Volatility-normalized 600s log-mid return."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    ret = (pl.col("mid_px") / pl.col("mid_px").shift(200)).log()
    expr = ret / (pl.col("rv_300s") + 1e-4)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="vol_adj_ret_600s",
    mechanism="10-minute log-mid return normalized by trailing rv_300s; aligns stationary trend exhaustion with 900s reversion horizon.",
    info_set="mid_px, rv_300s",
    inspiration="v3-R2: 600s horizon match for R1 Pillar 3 vol_adj_ret_300s",
    compute=compute,
)
