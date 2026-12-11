"""v3-R3: Cross-ETF relative 300s return amplified by aggressive sweep ratio."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("rel_ret_300s") * (1.0 + pl.col("sweep_vol_ratio_60s").fill_null(0.0))
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="sweep_weighted_relret_300s",
    mechanism="Cross-ETF 300s relative return weighted by (1 + sweep_vol_ratio_60s); amplifies cross-ETF dislocations driven by aggressive book-sweeping bursts.",
    info_set="rel_ret_300s, sweep_vol_ratio_60s",
    inspiration="v3-R3 Stage 2: sweep-amplified cross-ETF dislocation",
    compute=compute,
)
