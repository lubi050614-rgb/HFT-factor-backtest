"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_accel_jerk_div_15s: ACCELERATION-over-JERK dominance ratio on the
top-of-book imbalance. z(15s z-acceleration) divided by (1 + |z(15s z-jerk)|):
fires when the acceleration is extreme but the jerk (change-of-acceleration)
has faded -- a peaked acceleration that has stopped intensifying, one
derivative above vel_accel_div.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity, acceleration, jerk


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(d2z) / (1 + |z(d3z)|): acceleration-dominance over faded jerk.

    Denominator >= 1.0 so the ratio is bounded; maximal when acceleration z
    is extreme while jerk z is near zero (curvature break gone). Warm-up
    rows null.
    """
    z_e = _z(pl.col("oir"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    d3z_e = d2z_e - d2z_e.shift(LAG)
    tmp = part.select(
        d2z_e.alias("_d2z"), d3z_e.alias("_d3z")
    )
    tmp = tmp.select(
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
        _z(pl.col("_d3z"), W).alias("_zd3zz"),
    )
    return tmp.select(
        (pl.col("_zd2zz") / (1.0 + pl.col("_zd3zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_accel_jerk_div_15s",
    mechanism=(
        "Touch-acceleration peaked without curvature-break fuel: the z of "
        "the 15s z-acceleration of oir divided by (1 + |z of its 15s "
        "z-jerk|). The acceleration (2nd derivative) measures whether the "
        "touch rebuild velocity is speeding up; the jerk (3rd derivative = "
        "diff of acceleration) measures whether that acceleration is "
        "ITSELF changing. When the acceleration z is extreme but the jerk "
        "z has faded toward zero (denominator ~1), the acceleration has "
        "PEAKED -- it stopped intensifying and is about to decay. This is "
        "the 'acceleration outpacing its own rate-of-change' exhaustion: "
        "the touch repositioning was accelerating hard, but the "
        "acceleration just went flat (jerk ~0), meaning the acceleration "
        "has reached its apex and will roll off. Price follows the "
        "acceleration, so a peaked acceleration predicts imminent velocity "
        "decay and mean reversion at 15-30s. When jerk is still active "
        "(denominator grows), the acceleration is still changing -- could "
        "keep intensifying -- so the ratio shrinks. Sign carried by "
        "acceleration. Distinct from the admitted oir_vel_accel_div_15s "
        "(velocity in numerator, acceleration in denominator: that tests "
        "velocity outpacing acceleration; HERE acceleration is in the "
        "numerator and jerk in the denominator -- acceleration outpacing "
        "JERK, a higher-order exhaustion question) and from "
        "oir_zaccel_extreme_15s (acceleration x level product, which "
        "amplifies co-intensification)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: acceleration-over-jerk division -- the "
        "2nd derivative outpacing its own 3rd-derivative fuel."
    ),
    compute=compute,
)
