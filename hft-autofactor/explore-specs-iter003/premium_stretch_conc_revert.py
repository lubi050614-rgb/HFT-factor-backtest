"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_stretch_conc_revert: premium z-extreme AND touch-concentration extreme
on the SAME side -- displayed urgency propping a stretched gap is transient,
bet on reversion.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
EXT = 1.5  # sigma threshold for "extreme" on both legs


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
    """zp * |zc| gated on same-sign double 1.5-sigma extremes; warm-up null."""
    zp = _z(pl.col("iopv_premium"), W)
    zc = _z(_touch_conc_asym(), W)
    gate = (
        (zp.sign() == zc.sign())
        & (zp.abs() >= EXT)
        & (zc.abs() >= EXT)
    ).cast(pl.Float64)
    return part.select((zp * zc.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_stretch_conc_revert",
    mechanism=(
        "Display propping a stretched gap decays: zp * |zc| emitted ONLY "
        "when the premium level z AND the touch-concentration asymmetry z "
        "are BOTH beyond 1.5 sigma AND on the same side. A premium stretched "
        "to the high side with an extreme bid-touch stack (or low with an "
        "ask stack) is the state where displayed executable urgency is "
        "doing the most work to HOLD the displacement -- and extreme "
        "one-sided head-concentration is disproportionately transient "
        "display (round-8's 1.5-sigma revert cell): size posted to project "
        "urgency at a stretched price is pulled once it has served its "
        "purpose, and a stretched premium already sits exactly where AP "
        "creation/redemption economics want to close it. When the prop "
        "lifts, both legs unwind together, so value carries the premium "
        "sign and the prediction is NEGATIVE RankIC (fade the stretch). "
        "Opposite-side and non-extreme rows are exactly zero -- the "
        "opposite-side extreme is the panic-resolution cell, not this one."
    ),
    info_set="iopv_premium, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 8: same-side double-extreme intersection of "
        "the premium stretch regime and the touch-concentration spoof-"
        "revert regime."
    ),
    compute=compute,
)
