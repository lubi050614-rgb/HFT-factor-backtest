"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_jerk_vel_div_15s: JERK-over-VELOCITY dominance ratio on the top-of-book
imbalance. z(15s z-jerk) divided by (1 + |z(15s z-velocity)|): fires when the
jerk (curvature break) is extreme but the velocity has NOT yet built up -- an
early-stage regime break where the acceleration just changed but price hasn't
moved yet, anticipating the move.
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
    """z(d3z) / (1 + |z(dz)|): jerk-dominance over moderate velocity.

    Denominator >= 1.0 so the ratio is bounded; maximal when jerk z is
    extreme while velocity z is near zero (motion not yet built). Warm-up
    rows null.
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
        (pl.col("_zd3zz") / (1.0 + pl.col("_zdzz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_jerk_vel_div_15s",
    mechanism=(
        "Touch curvature break without motion yet: the z of the 15s "
        "z-jerk of oir divided by (1 + |z of its 15s z-velocity|). The "
        "jerk (3rd derivative) measures an abrupt change in the "
        "acceleration -- a curvature break. When the jerk z is extreme "
        "but the velocity z is near zero (denominator ~1), the touch "
        "regime's acceleration JUST changed but the velocity has not yet "
        "built up: the market makers just switched quoting behavior "
        "(e.g., from intensifying to decelerating, or vice versa) but the "
        "level hasn't moved yet. This is an early-stage reversal signal: "
        "the curvature break anticipates the velocity change, which "
        "anticipates the level change. When the velocity IS already "
        "extreme (denominator grows), the jerk has already translated "
        "into motion -- the signal is late, the move is priced in, so the "
        "ratio shrinks. Sign carried by jerk, so the direction of the "
        "curvature break (positive = acceleration increasing, negative = "
        "acceleration decreasing) predicts the next velocity direction. "
        "Distinct from the admitted oir_vel_accel_div_15s (velocity in "
        "numerator, acceleration in denominator: that captures "
        "overextended velocity; HERE jerk is in the numerator and "
        "velocity in the denominator -- the OPPOSITE economic question, "
        "capturing the pre-motion curvature break, not the post-motion "
        "exhaustion) and from oir_zjerk_extreme_15s (jerk x level "
        "product, which amplifies co-intensification rather than "
        "isolating jerk-dominance-over-moderate-velocity)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: jerk-over-velocity division -- the "
        "inverse of vel_accel_div's logic, capturing early-stage "
        "curvature breaks before motion builds."
    ),
    compute=compute,
)
