"""Explore-lane prototype spec (iter-003 R7C, family R7C).

oir_zjerk_vel_agree_15s: jerk x velocity CO-FIRE on oir. value = d3z * dz *
|z| * (d3z.sign()==dz.sign()). When the regime is moving (velocity) AND
its curvature is breaking in the direction of travel (jerk same sign as
velocity), it marks an intensifying directional move whose acceleration
just shifted further in the direction of motion.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG = 5


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * dz * |z| when jerk and velocity signs agree; 0 otherwise.

    Warm-up rows null (z warm-up propagates through three shifts).
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    agree = (d3z.sign() == dz.sign()).cast(pl.Float64)
    return part.select((d3z * dz * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zjerk_vel_agree_15s",
    mechanism=(
        "Jerk-velocity co-fire on the touch: the 15s jerk of z_300(oir) "
        "multiplied by the 15s velocity, weighted by |z|, emitted ONLY "
        "when jerk and velocity point the same direction. When the "
        "top-of-book imbalance regime is already moving (non-zero dz) and "
        "its curvature is breaking in the direction of travel (d3z same "
        "sign as dz), the motion is ACCELERATING further in its current "
        "direction -- the regime's velocity just shifted up a gear. This "
        "is the signature of an intensifying directional quoting push: "
        "market makers were already tilting the touch one way and the "
        "rate of intensification just increased, not just the level. "
        "Weighted by |z| so the co-fire matters only against a stretched "
        "touch regime. Rows where jerk opposes velocity (decelerating "
        "motion) are zero: those mark exhaustion/reversion, a different "
        "economic event captured by other factors. Distinct from "
        "oir_zjerk_extreme_15s (jerk alone): the velocity co-fire "
        "requires the break to be in the direction of active motion, "
        "filtering out curvature breaks against a stationary regime."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7C family brief: jerk x velocity signed agreement -- "
        "isolates intensifying directional moves whose curvature is "
        "breaking in the direction of travel, a stricter event than "
        "jerk alone."
    ),
    compute=compute,
)
