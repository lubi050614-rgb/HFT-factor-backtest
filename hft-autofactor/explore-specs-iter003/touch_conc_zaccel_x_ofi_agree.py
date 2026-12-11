"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zaccel_x_ofi_agree: second difference of the touch-concentration
z-score, weighted by |z_300(ofi_15s)| and emitted only when fresh 15s
book-delta flow shares the acceleration's sign. The single ofi leg of the
admitted triple.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs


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
    """zaccel * |z_ofi15| gated on ofi sharing the accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (za.sign() == zf.sign()).cast(pl.Float64)
    return part.select((za * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_ofi_agree",
    mechanism=(
        "Accelerating queue-piling under aggressor-flow confirmation: the "
        "second difference of the touch-concentration asymmetry z-score "
        "over successive 15s steps, weighted by |z_300(ofi_15s)| and "
        "emitted ONLY when fresh 15s order-flow imbalance shares the "
        "acceleration's sign; gate-failure rows are exactly zero. This is "
        "the single-leg decomposition of the admitted "
        "touch_conc_zaccel_x_oir_x_ofi_triple: it isolates what the "
        "aggressor-flow leg alone confirms when executable curvature is "
        "compounding. Steepening one-sided piling at the touch while real "
        "book-delta flow arrives on the SAME side is urgency being "
        "validated by actual order flow rather than display alone, so the "
        "pulse's impact continues in its sign direction. Predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R12B direction 1: the missing single non-premium legs "
        "of the admitted acceleration triple -- here the ofi_15s "
        "aggressor-flow leg alone."
    ),
    compute=compute,
)
