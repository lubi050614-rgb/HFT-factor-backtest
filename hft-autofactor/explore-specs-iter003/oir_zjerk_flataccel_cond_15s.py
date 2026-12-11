"""Explore-lane prototype spec (iter-003 R7C, family R7C).

oir_zjerk_flataccel_cond_15s: flat-acceleration-CONDITIONAL jerk on oir.
The de-correlator variant: d3z * |z| * (1/(1 + |z(d2z)|)). The soft factor
amplifies jerk when the acceleration regime is flat (z(d2z)~0 -> factor~1,
where jerk carries info z-accel cannot see) and suppresses it when accel is
extreme (|z(d2z)|->inf -> factor->0, where z-accel already dominates).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * |z| * (1/(1 + |z(d2z)|)) -- jerk amplified when accel is flat.

    Warm-up rows null (z warm-up propagates through three shifts; the
    double-z on d2z adds another W rows of warm-up).
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    z_d2z = _z(d2z, W)           # z-score of acceleration itself (double-z)
    soft_factor = 1.0 / (1.0 + z_d2z.abs())
    return part.select((d3z * z.abs() * soft_factor).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zjerk_flataccel_cond_15s",
    mechanism=(
        "Flat-acceleration-conditional jerk on the touch: the 15s jerk of "
        "z_300(oir) weighted by |z| and by a soft down-weight 1/(1+|z(d2z)|) "
        "that AMPLIFIES jerk when the acceleration regime is flat "
        "(z(d2z)~0 -> factor~1) and SUPPRESSES it when acceleration is "
        "extreme (|z(d2z)|->inf -> factor->0). This is the clean "
        "de-correlator from z-accel: jerk's defining property is that it "
        "fires on curvature BREAKS (a steady extreme acceleration scores "
        "~0 for jerk but maximally for z-accel), so conditioning jerk on "
        "flat-acceleration regimes isolates exactly the rows where jerk "
        "carries information z-accel cannot -- the moments where the "
        "touch-regime acceleration was steady and JUST BROKE. "
        "Economically: a market maker posting at a steady acceleration "
        "(smoothly intensifying one-sided quoting) that abruptly changes "
        "cadence is signaling a regime switch; weighting those rows by "
        "|z| ensures the break matters only against an already-stretched "
        "touch. The soft 1/(1+|.|) form avoids a hard binary gate that "
        "would discard useful signal at the boundary."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7C family brief: jerk is rho~0.86-0.88 with z-accel on "
        "the same base; the flat-accel conditional is the cleanest "
        "de-correlator -- it suppresses jerk exactly where z-accel "
        "dominates (extreme accel) and amplifies it where z-accel is "
        "uninformative (flat accel)."
    ),
    compute=compute,
)
