"""v3-R4 Synthetic IOPV: 300s rolling mean of Synthetic IOPV velocity."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("iopv_velocity").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_vel_persist_300s",
    mechanism="300s rolling mean of 3s Synthetic IOPV velocity (bps/s); measures sustained underlying constituent basket momentum vs exhaustion.",
    info_set="iopv_velocity",
    inspiration="v3-R4 Synthetic IOPV: underlying basket velocity persistence",
    compute=compute,
)
