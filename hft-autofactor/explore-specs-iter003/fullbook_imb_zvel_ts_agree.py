"""Explore-lane prototype spec (iter-003 R7A, family R7A).

fullbook_imb_zvel_ts_agree: timescale CONFIRMATION gate on the full-book
imbalance z-VELOCITY. Fast 15s z-velocity amplified by slow 60s z-velocity
magnitude, ONLY when both velocities agree in direction; zero on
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


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null when denominator is 0."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """dz15 * |dz60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(_fullbook_imb(), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select((dz15 * dz60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zvel_ts_agree",
    mechanism=(
        "Timescale-confirmation velocity on the broad book: the fast 15s "
        "z-velocity of z_300(full-book imbalance), amplified by the slow "
        "60s z-velocity magnitude, emitted ONLY when both velocities "
        "agree in direction. The full-book imbalance sees passive depth "
        "beyond level 5 -- outer-queue institutional tilt. Velocity "
        "(first derivative dz) measures the speed of the broad-book "
        "rebuild; agreement between 15s and 60s velocities means the "
        "short- and long-horizon passive programs are committing the "
        "outer queue in the same direction at compatible speeds -- "
        "coordinated institutional repositioning rather than a "
        "single-scale flicker. The |z| weight confines the signal to "
        "stretched regimes. Disagreement rows are exactly zero: opposing "
        "outer-queue rebuild speeds across timescales are noise. "
        "Distinct from fullbook_imb_zaccel_ts_agree (round-6, the "
        "2nd-derivative version): acceleration isolates changing "
        "velocity; velocity isolates coordinated direction at both "
        "scales. A broad-book regime can have matched velocities without "
        "accelerating (steady coordinated outer-queue rebuild), carrying "
        "distinct information from curvature confirmation."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7A family brief direction 2: extend the ts_agree gate "
        "from z-acceleration to z-VELOCITY on the full-book base. The "
        "outer-queue substrate is where round-2/3 found the strongest "
        "single-scale signals; the velocity-confirmation variant tests "
        "whether coordinated multi-horizon broad-book repositioning is a "
        "distinct economic event."
    ),
    compute=compute,
)
