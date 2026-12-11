"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_accel_div_60s: LONG-WINDOW premium exhaustion quotient -- z of
the 60s z-velocity of z_300(iopv_premium) divided by (1 + |z of its 60s
z-acceleration|). Minute-scale drift whose curvature has spent itself marks
a program whose active phase is over.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 300s trailing z window
LAG = 20  # 20 x 3s rows = 60s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(dz60) / (1 + |z(d2z60)|); warm-up rows null."""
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
    name="premium_vel_accel_div_60s",
    mechanism=(
        "Long-window premium exhaustion quotient: the z of the 60s "
        "z-velocity of z_300(iopv_premium) divided by (1 + |z of its "
        "60s z-acceleration|). The 60s derivative pair looks through "
        "single-cycle quote chop to minute-scale drift and fade: a "
        "premium thrust sustained for a full minute whose acceleration "
        "has since spent itself is a program whose ACTIVE phase is over "
        "-- the remaining AP closure flow now dominates and the ETF "
        "reverts against the stale drift, while still-accelerating "
        "minute-long moves are demoted by the growing denominator. "
        "Sign is carried by the velocity (predicted negative RankIC, "
        "i.e. reversion, at 30-900s). Slow sibling of "
        "premium_vel_accel_div_15s; the pair maps premium exhaustion "
        "across timescales."
    ),
    info_set="iopv_premium",
    inspiration=(
        "iter-003 R9A family brief direction 12: the z-velocity / "
        "(1 + |z-accel|) exhaustion form with longer derivative "
        "windows, on the premium base."
    ),
    compute=compute,
)
