"""Explore-lane prototype spec (iter-003 R7, family R7B).

microprice_dev_vel_accel_div_15s: velocity-over-acceleration DOMINANCE ratio
on the microprice deviation (micro minus mid, bps). z(15s z-velocity) divided
by (1 + |z(15s z-accel)|): fires when the fair-value-lead rebuild velocity is
extreme but its acceleration has faded -- a stale microprice push about to
snap back as the book catches up.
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
    maximal when the velocity z is extreme while the acceleration z is near
    zero (curvature gone). Warm-up rows null.
    """
    z_e = _z(pl.col("microprice_dev"), W)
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
    name="microprice_dev_vel_accel_div_15s",
    mechanism=(
        "Fair-value-lead overextension vs its curvature fuel: the z of the "
        "15s z-velocity of microprice_dev divided by (1 + |z of its 15s "
        "z-acceleration|). microprice_dev (micro minus mid, bps) is the "
        "queue-weighted fair-value lead: it moves when the heavy side of "
        "the book shifts, ahead of the mid. Its velocity (how fast the "
        "lead is rebuilding) and its acceleration (whether that rebuild is "
        "speeding up) together define the pressure trajectory. When the "
        "velocity regime reads extreme but acceleration has faded toward "
        "zero (denominator ~1), the microprice motion is running ahead of "
        "its own curvature fuel -- the queue-weighted lead pushed hard and "
        "then stopped intensifying, characteristic of a stale microprice "
        "deviation about to snap back as the mid catches up; when "
        "acceleration is still strong, the denominator grows and SHRINKS "
        "the ratio, demoting the still-fueled moves. Sign carried by "
        "velocity, preserving the direction of the overextension. Distinct "
        "from the admitted oir_vel_accel_div_15s (different base: oir "
        "measures touch tilt, microprice_dev measures the queue-weighted "
        "fair-value LEAD -- a different economic object) and from "
        "microprice_dev_zvel_extreme_15s (level x velocity product, which "
        "amplifies co-intensification rather than isolating "
        "velocity-dominance-over-faded-curvature)."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7-B family brief: velocity/acceleration division on the "
        "microprice_dev base; the fair-value lead should show exhaustion "
        "when its velocity outruns dead curvature."
    ),
    compute=compute,
)
