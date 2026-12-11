"""v3-R3: Market-wide peer OFI minus self OFI (cross-ETF order-flow lead-lag)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def _z(x: pl.Expr, w: int) -> pl.Expr:
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    return pl.when(s.is_not_null() & (s > 0)).then((x - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))

def compute(part: pl.DataFrame) -> pl.Series:
    diff = _z(pl.col("mkt_ofi_60s"), W) - _z(pl.col("ofi_60s"), W)
    expr = diff.rolling_mean(window_size=20, min_samples=20)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="mkt_ofi_minus_self_300s",
    mechanism="60s smoothed divergence between peer-ETF market OFI z-score and self OFI z-score; captures cross-ETF order-flow lead-lag and lagging-book catch-up.",
    info_set="mkt_ofi_60s, ofi_60s",
    inspiration="v3-R3 Stage 2: cross-ETF OFI lead-lag",
    compute=compute,
)
