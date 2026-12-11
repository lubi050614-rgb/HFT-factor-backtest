"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zaccel_x_zext_oir_agree: commitment burst -- the touch-
concentration z-acceleration weighted by the EXTREME touch z-level
(|z_300| >= 1.5), emitted only when oir shares the acceleration's sign.
Accelerating AND extreme at once.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """zaccel * |zc| gated on |zc|>=1.5 AND oir sharing accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zo = _z(pl.col("oir"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    agree = (za.sign() == zo.sign()).cast(pl.Float64)
    return part.select((za * zc.abs() * ext * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_zext_oir_agree",
    mechanism=(
        "Commitment burst: the touch-concentration z-acceleration (second "
        "difference over successive 15s steps) weighted by the stretched "
        "touch z-level and emitted ONLY when |z_300(touch-conc)| >= 1.5 "
        "AND z_300(oir) shares the ACCELERATION's sign; sub-threshold or "
        "conflicting rows are exactly zero. This crosses the two live "
        "touch axes -- extremity and curvature -- inside one event: an "
        "already-extreme one-sided touch whose curvature is STILL "
        "compounding in a direction the resting regime confirms is "
        "commitment piling on commitment, not a stretched display waiting "
        "to snap back. It is the dynamic complement of the admitted "
        "touch_conc_asym_1p5sig_revert_15s: that factor owns unconfirmed "
        "extremes reverting, this one owns confirmed extremes "
        "accelerating onward. Predicted positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir",
    inspiration=(
        "iter-003 R12B direction 3: cross-order interaction zaccel x zext "
        "-- accelerating AND extreme simultaneously, agree-gated on oir."
    ),
    compute=compute,
)
