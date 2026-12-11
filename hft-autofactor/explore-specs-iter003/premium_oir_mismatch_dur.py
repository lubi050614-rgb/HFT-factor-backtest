"""Explore-lane prototype spec (iter-003 R10, family R10C).

premium_oir_mismatch_dur: trailing 300s SHARE of rows where the premium
velocity z-sign and the resting oir z-sign DISAGREE, signed by the PREMIUM
-- duration form of the round-8 divergence/reversion cell.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(premium vel z) x share of premium-vs-oir sign mismatch."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    mm = (zv.sign() != zo.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_oir_mismatch_dur",
    mechanism=(
        "Duration form of the round-8 divergence cell: the trailing-300s SHARE "
        "of rows where the premium velocity z-sign and the resting oir z-sign "
        "disagree, signed by the PREMIUM direction. The admitted round-8 "
        "premium_vel_x_oir_div isolated the instantaneous gated product of a "
        "premium drifting AGAINST the book and found it reverts; this measures "
        "how PERSISTENTLY that divergence has been in force. A premium that has "
        "been expanding while the top-of-book is ask-heavy (or compressing while "
        "bid-heavy) for minutes has no resting-interest support, so AP "
        "creation/redemption restoration meets no opposing wall and the gap SNAPS "
        "BACK -- the ETF mid reverts against the premium drift. Value carries the "
        "premium sign, hence the prediction is a NEGATIVE RankIC. Share/duration "
        "form is essential: a momentary divergence is wobble, a multi-minute one "
        "is an unsupported regime. Warm-up null, never zero-filled."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R10C family brief: duration/share port of the admitted round-8 "
        "premium-vs-oir divergence (reversion) cell, signed by the premium for "
        "the negative-IC fade prediction."
    ),
    compute=compute,
)
