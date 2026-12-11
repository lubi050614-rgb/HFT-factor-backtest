"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_vel_jerk_div_15s: velocity-over-JERK dominance ratio on the top-of-book
imbalance. z(15s z-velocity) divided by (1 + |z(15s z-jerk)|): fires when the
velocity is extreme but the JERK (3rd derivative = change-of-acceleration)
has faded -- a coasting velocity whose curvature-break fuel is gone, one
derivative deeper than vel_accel_div.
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
    """z(dz) / (1 + |z(d3z)|): velocity-dominance over faded jerk.

    Denominator >= 1.0 so the ratio is bounded; maximal when velocity z is
    extreme while jerk z is near zero (curvature break gone). Warm-up rows
    null.
    """
    z_e = _z(pl.col("oir"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    d3z_e = d2z_e - d2z_e.shift(LAG)
    tmp = part.select(
        dz_e.alias("_dz"), d3z_e.alias("_d3z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d3z"), W).alias("_zd3zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd3zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_vel_jerk_div_15s",
    mechanism=(
        "Touch-rebuild velocity coasting without curvature-break fuel: the "
        "z of the 15s z-velocity of oir divided by (1 + |z of its 15s "
        "z-jerk|). The jerk (3rd derivative = diff of acceleration) "
        "measures whether the acceleration is ITSELF abruptly changing -- "
        "a curvature break. When the velocity z is extreme but the jerk z "
        "has faded toward zero (denominator ~1), the touch velocity is "
        "coasting at an extreme without any fresh curvature break to "
        "sustain or reverse it -- the acceleration has gone FLAT (steady "
        "deceleration or steady zero), meaning the velocity will decay "
        "passively. This is a DEEPER exhaustion than vel_accel_div: there, "
        "acceleration fading means the velocity stopped speeding up; here, "
        "jerk fading means the acceleration itself stopped changing, so "
        "the velocity is truly untended -- no curvature event is left to "
        "refuel it. When the jerk is still active (denominator grows), a "
        "fresh curvature break is happening that could reignite the "
        "velocity, so the ratio shrinks. Sign carried by velocity. "
        "Distinct from the admitted oir_vel_accel_div_15s (acceleration in "
        "denominator: that tests whether the 2nd derivative has faded; "
        "jerk in denominator tests the 3rd derivative -- a different, "
        "deeper exhaustion question) and from oir_zjerk_extreme_15s (jerk "
        "x level product, which amplifies co-intensification)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: generalize the vel_accel_div template "
        "one derivative deeper -- velocity outpacing its jerk (curvature-"
        "break) fuel."
    ),
    compute=compute,
)
