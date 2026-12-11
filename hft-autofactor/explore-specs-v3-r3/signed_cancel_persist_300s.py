"""v3-R3: 300s persistent signed cancel imbalance (bid vs ask quote pulling)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("signed_cancel_imb_60s").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="signed_cancel_persist_300s",
    mechanism="300s rolling mean of signed bid-vs-ask cancel imbalance across SSE+SZSE; measures persistent one-sided liquidity pulling.",
    info_set="signed_cancel_imb_60s",
    inspiration="v3-R3 Stage 2: signed quote-pulling microstructure",
    compute=compute,
)
