"""v3-R1 Family A: Deep full-book reserve vs displayed top-5 depth divergence."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100  # 300s

def _z(expr: pl.Expr, w: int) -> pl.Expr:
    m = expr.rolling_mean(window_size=w, min_samples=w)
    s = expr.rolling_std(window_size=w, min_samples=w)
    return pl.when(s.is_not_null() & (s > 0)).then((expr - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))

def compute(part: pl.DataFrame) -> pl.Series:
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    fbi = pl.when((tb + ta) > 0).then((tb - ta) / (tb + ta)).otherwise(pl.lit(None, dtype=pl.Float64))
    expr = _z(fbi, W) - _z(pl.col("wdi"), W)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="fbi_minus_wdi_z300",
    mechanism="300s z-score divergence between full-book reserve imbalance and top-5 displayed WDI; captures hidden deep-book institutional liquidity positioning orthogonal to touch imbalance.",
    info_set="total_bid_vol, total_ask_vol, wdi",
    inspiration="v3-R1 Family A: deep reserve vs displayed book",
    compute=compute,
)
