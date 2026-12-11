"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_accel_div_15s: premium EXHAUSTION quotient -- z of the 15s
z-velocity of z_300(iopv_premium) divided by (1 + |z of its 15s
z-acceleration|): large when premium drift is extreme but its curvature fuel
has faded (overextended), shrunk when acceleration still backs the velocity.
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
    """z(dz) / (1 + |z(d2z)|): velocity-dominance over faded acceleration.

    Denominator >= 1.0 so the ratio is bounded and never blows up; it is
    maximal when the velocity z is extreme while the acceleration z is
    near zero (curvature gone). Warm-up rows null.
    """
    z_e = _z(pl.col("iopv_premium"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"), dz_e.alias("_dz"), d2z_e.alias("_d2z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_accel_div_15s",
    mechanism=(
        "Premium exhaustion quotient: the z of the 15s z-velocity of "
        "z_300(iopv_premium) divided by (1 + |z of its 15s "
        "z-acceleration|). When premium drift velocity reads extreme "
        "but its curvature has faded toward zero (denominator ~1), the "
        "displacement is running ahead of its own fuel -- an "
        "overextended thrust where AP creation/redemption capacity is "
        "about to bind and the ETF mid reverts against the drift; "
        "strong continuing acceleration grows the denominator and "
        "correctly demotes still-fueled moves. Sign is carried by the "
        "velocity, so the prediction is a NEGATIVE RankIC (reversion of "
        "the overextended premium) at 15-300s. Ports the admitted "
        "oir_vel_accel_div_15s exhaustion form to the premium base; "
        "unlike the plain premium z-derivatives killed in round 5, "
        "velocity here enters normalized by its own curvature -- an "
        "exhaustion question, not a raw direction question."
    ),
    info_set="iopv_premium",
    inspiration=(
        "iter-003 R9A family brief direction 10: the vel_accel_div "
        "exhaustion quotient that worked on oir, applied to the "
        "premium regime."
    ),
    compute=compute,
)
