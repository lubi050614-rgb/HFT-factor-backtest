"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_accel_vel_div_inv_15s: INVERSE exhaustion -- acceleration-over-VELOCITY
dominance ratio on the top-of-book imbalance. z(15s z-acceleration) divided
by (1 + |z(15s z-velocity)|): fires when the acceleration is extreme but the
velocity has NOT built up -- a curvature push that isn't translating into
motion, signaling fakeout/reversal. This is the numerator/denominator SWAP
of oir_vel_accel_div_15s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(d2z) / (1 + |z(dz)|): acceleration-dominance over moderate velocity.

    Denominator >= 1.0 so the ratio is bounded; maximal when acceleration z
    is extreme while velocity z is near zero (push not translating into
    motion). Warm-up rows null.
    """
    z_e = _z(pl.col("oir"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        dz_e.alias("_dz"), d2z_e.alias("_d2z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    return tmp.select(
        (pl.col("_zd2zz") / (1.0 + pl.col("_zdzz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_accel_vel_div_inv_15s",
    mechanism=(
        "Touch curvature push without velocity backing -- fakeout signal: "
        "the z of the 15s z-acceleration of oir divided by (1 + |z of its "
        "15s z-velocity|). The acceleration (2nd derivative) measures "
        "whether the touch rebuild velocity is speeding up; the velocity "
        "(1st derivative) measures the actual motion. When the "
        "acceleration z is extreme but the velocity z is near zero "
        "(denominator ~1), the curvature is changing rapidly -- market "
        "makers are aggressively re-accelerating the touch rebuild -- but "
        "the velocity itself hasn't built up. This ACCELERATION-WITHOUT-"
        "VELOCITY mismatch is the signature of a fakeout: the quoting "
        "behavior just changed violently, but the level hasn't actually "
        "moved yet. If the push were real, velocity would be backing it "
        "(denominator grows, ratio shrinks); the absence of velocity "
        "means the acceleration spike is a head-fake -- the book is "
        "curving but not translating, and the curvature will collapse "
        "back. Sign carried by acceleration, predicting the direction of "
        "the failed push (which reverts). Distinct from the admitted "
        "oir_vel_accel_div_15s (velocity in numerator, acceleration in "
        "denominator: that captures overextended velocity about to "
        "exhaust -- a POST-motion signal; HERE acceleration is in the "
        "numerator and velocity in the denominator -- capturing a "
        "curvature push that ISN'T translating into motion, the OPPOSITE "
        "economic question: a pre-motion fakeout/reversal signal, not a "
        "post-motion exhaustion signal)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: inverse exhaustion -- the "
        "numerator/denominator SWAP of vel_accel_div, capturing "
        "acceleration firing without velocity backing (fakeout/reversal)."
    ),
    compute=compute,
)
