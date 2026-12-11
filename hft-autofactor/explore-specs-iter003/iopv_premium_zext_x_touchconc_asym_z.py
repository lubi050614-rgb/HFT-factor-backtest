"""Explore-lane prototype spec (iter-003 R9, family R9B).

iopv_premium_zext_x_touchconc_asym_z: stretched-premium regime gate -- the
touch-concentration asymmetry z emitted ONLY when |z_300(premium)| >= 1.5:
which way the stacked executable touch points while the gap is stretched.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
EXT = 1.5  # sigma threshold for a stretched premium regime


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """zc gated on |z_300(premium)| >= 1.5; warm-up rows null."""
    zp = _z(pl.col("iopv_premium"), W)
    zc = _z(_touch_conc_asym(), W)
    ext = (zp.abs() >= EXT).cast(pl.Float64)
    return part.select((zc * ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="iopv_premium_zext_x_touchconc_asym_z",
    mechanism=(
        "Which way the stacked touch points when the gap is stretched: the "
        "z_300 touch-concentration asymmetry emitted ONLY in the |z_300 "
        "premium| >= 1.5 regime. When the ETF/AP gap is unusually wide, "
        "restoration arbitrage is queued but not yet executed, and the "
        "direction of the executable layer decides the near-term path: a "
        "bid-stacked touch says genuine ETF demand is still paying up "
        "despite the stretch (displacement holds, price extends with the "
        "stack), an ask-stacked touch says supply is already assembling at "
        "the tradeable level (restoration starting, price resolves back). "
        "Outside the stretched regime the touch signal is diluted by "
        "ordinary two-sided quoting, so the gate concentrates the sample "
        "where the conditional information is sharpest. Directional value "
        "carries the touch sign (predicted positive RankIC); non-stretched "
        "rows are exactly zero, making this a pure regime-conditional touch "
        "factor rather than another premium factor."
    ),
    info_set="iopv_premium, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 7: stretched-premium regime x touch-layer "
        "state -- conditioning the executable queue direction on the "
        "premium-extreme regime where AP resolution is imminent."
    ),
    compute=compute,
)
