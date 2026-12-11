"""Explore-lane prototype spec (iter-003 R7C, family R7C).

microprice_dev_zjerk_flataccel_cond_15s: flat-acceleration-CONDITIONAL
jerk on the microprice deviation. d3z * |z| * (1/(1 + |z(d2z)|)) --
amplifies jerk when the microprice-pressure acceleration is flat,
suppresses when extreme.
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
    z = _z(pl.col("microprice_dev"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    z_d2z = _z(d2z, W)           # z-score of acceleration itself (double-z)
    soft_factor = 1.0 / (1.0 + z_d2z.abs())
    return part.select((d3z * z.abs() * soft_factor).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zjerk_flataccel_cond_15s",
    mechanism=(
        "Flat-acceleration-conditional jerk on the microprice deviation: "
        "the 15s jerk of z_300(microprice_dev) weighted by |z| and by "
        "1/(1+|z(d2z)|) that amplifies jerk when the pressure-gradient "
        "acceleration is flat and suppresses it when extreme. The "
        "microprice deviation is the pressure-weighted pull away from the "
        "mid; its jerk captures abrupt curvature breaks in how the touch "
        "is pulling. Conditioning on flat-acceleration isolates the rows "
        "where the pressure was evolving smoothly and JUST broke cadence "
        "-- a market maker that was steadily intensifying one-sided "
        "pressure and abruptly changed the rate of intensification. These "
        "rows are invisible to z-accel (which fires on extreme "
        "acceleration, not on the cessation of smooth acceleration), so "
        "the conditional variant is orthogonal to both "
        "microprice_dev_zaccel_extreme and microprice_dev_zjerk_extreme. "
        "Weighted by |z| so the break matters only against an "
        "already-stretched pressure regime."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7C family brief: the flat-accel conditional applied to "
        "microprice_dev, which carries pressure-gradient info distinct "
        "from pure book-imbalance bases."
    ),
    compute=compute,
)
