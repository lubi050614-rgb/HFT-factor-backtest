"""v3-R3: 300s persistent aggressive multi-level book-sweeping imbalance."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("signed_sweep_imb_60s").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="signed_sweep_persist_300s",
    mechanism="300s rolling mean of signed aggressive multi-level sweep volume imbalance; tracks persistent institutional book-walking pressure.",
    info_set="signed_sweep_imb_60s",
    inspiration="v3-R3 Stage 2: aggressive book-sweep flow",
    compute=compute,
)
