"""v3-R4 Synthetic IOPV: Intraday causal demeaned Synthetic IOPV premium (bps)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    x = pl.col("iopv_premium")
    csum = x.fill_null(0.0).cum_sum()
    ccnt = x.is_finite().cast(pl.Float64).cum_sum()
    cmean = pl.when(ccnt >= 20).then(csum / ccnt).otherwise(pl.lit(None, dtype=pl.Float64))
    return part.select((x - cmean).alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="iopv_prem_demean_day",
    mechanism="Causal intraday demeaned Synthetic IOPV premium in bps (after 60s warmup); eliminates static prior-close NAV basis while retaining exact bps dislocation magnitude.",
    info_set="iopv_premium",
    inspiration="v3-R4 Synthetic IOPV: intraday de-based premium level",
    compute=compute,
)
