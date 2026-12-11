"""Explore-lane prototype spec (iter-003 R7A, family R7A).

microprice_dev_zvel_ts_agree: timescale CONFIRMATION gate on the
microprice-deviation z-VELOCITY. Fast 15s z-velocity amplified by slow 60s
z-velocity magnitude, ONLY when both velocities agree in direction; zero on
disagreement. Weighted by |z|.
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
    z = _z(pl.col("microprice_dev"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select((dz15 * dz60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zvel_ts_agree",
    mechanism=(
        "Timescale-confirmation velocity on the queue-weighted fair-value "
        "lead: the fast 15s z-velocity of z_300(microprice_dev), "
        "amplified by the slow 60s z-velocity magnitude, emitted ONLY "
        "when both velocities agree in direction. microprice_dev (micro "
        "minus mid, in px) carries the queue-weighted fair-value lead. "
        "Velocity (first derivative dz) measures the speed of divergence "
        "between queue-weighted and quoted fair value; agreement between "
        "15s and 60s velocities means the short- and long-horizon queue-"
        "reweighting processes are moving the fair-value lead in the "
        "same direction at compatible speeds -- coordinated informed "
        "repositioning, not a single-scale flicker. The |z| weight keeps "
        "the signal in stretched regimes. Disagreement rows are exactly "
        "zero: opposing fair-value-lead speeds across timescales are "
        "noise. Distinct from microprice_dev_zaccel_ts_agree (R7A "
        "sibling, the 2nd-derivative version): acceleration isolates "
        "changing velocity; velocity isolates coordinated direction at "
        "both scales. The two are duals -- a fair-value-lead regime can "
        "exhibit matched velocities without accelerating (steady "
        "coordinated queue drift), an event class the acceleration "
        "template cannot capture."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7A family brief direction 2: extend the ts_agree gate "
        "from z-acceleration to z-VELOCITY on the microprice_dev base. "
        "Round-5 found microprice_dev_zvel_2sig_extreme_15s was the "
        "strongest admitted velocity-extremeness variant; the "
        "timescale-confirmation upgrade is the natural next step."
    ),
    compute=compute,
)
