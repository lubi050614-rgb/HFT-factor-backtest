"""Explore-lane prototype spec (iter-003 R7A, family R7A).

oir_zvel_ts_agree: timescale CONFIRMATION gate on the oir z-VELOCITY (the
first derivative, one notch below z-acceleration). Fast 15s z-velocity
amplified by slow 60s z-velocity magnitude, ONLY when both velocities agree
in direction; zero on disagreement. Weighted by |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """dz15 * |dz60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("oir"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select((dz15 * dz60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zvel_ts_agree",
    mechanism=(
        "Timescale-confirmation velocity on the touch imbalance: the fast "
        "15s z-velocity of z_300(oir), amplified by the slow 60s "
        "z-velocity magnitude, emitted ONLY when both velocities point "
        "the same direction. Velocity (first derivative dz) measures the "
        "speed of the touch-rebuild regime; agreement between the 15s "
        "and 60s velocities means the short- and long-horizon quoting "
        "programs are committing in the same direction at compatible "
        "speeds -- a coordinated rebuild rather than a single-scale "
        "flicker. The product form scales with confirmation STRENGTH: a "
        "weak 60s velocity barely amplifies, a strong one doubles the "
        "fast signal. The |z| weight keeps the signal confined to "
        "regimes that are already stretched versus their 300s norm. "
        "Disagreement rows are exactly zero: opposing rebuild speeds "
        "across timescales are noise. Distinct from oir_zaccel_ts_agree "
        "(round-6, the 2nd-derivative version): acceleration isolates "
        "INTENSIFYING regimes (changing velocity); velocity isolates "
        "COORDINATED regimes (matching direction at both scales). The "
        "two carry distinct economic information -- a regime can have "
        "matched velocities without accelerating (steady coordinated "
        "rebuild), or acceleration without matched velocities (one scale "
        "speeding up while the other slows)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7A family brief direction 2: extend the ts_agree gate "
        "from z-acceleration to z-VELOCITY. The round-6 winner was the "
        "acceleration template; velocity is the natural dual -- it tests "
        "whether timescale confirmation operates at the first-derivative "
        "level or is unique to curvature."
    ),
    compute=compute,
)
