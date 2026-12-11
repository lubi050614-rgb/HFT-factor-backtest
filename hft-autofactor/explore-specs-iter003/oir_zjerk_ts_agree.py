"""Explore-lane prototype spec (iter-003 R7C, family R7C).

oir_zjerk_ts_agree: timescale CONFIRMATION gate on oir z-jerk. The fast
15s z-jerk (directional) amplified by the slow 60s z-jerk magnitude, but
ONLY when both jerks point the same direction (confirmation); zero on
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
    """d3z15 * |d3z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("oir"), W)
    # Fast 15s ladder
    dz15 = z - z.shift(LAG15)
    d2z15 = dz15 - dz15.shift(LAG15)
    d3z15 = d2z15 - d2z15.shift(LAG15)
    # Slow 60s ladder
    dz60 = z - z.shift(LAG60)
    d2z60 = dz60 - dz60.shift(LAG60)
    d3z60 = d2z60 - d2z60.shift(LAG60)
    agree = (d3z15.sign() == d3z60.sign()).cast(pl.Float64)
    return part.select((d3z15 * d3z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zjerk_ts_agree",
    mechanism=(
        "Timescale-confirmation jerk on the touch: the fast 15s z-jerk of "
        "z_300(oir), amplified by the slow 60s z-jerk magnitude, emitted "
        "ONLY when both jerks point the same direction. When the "
        "top-of-book imbalance regime is already stretched (high |z|) and "
        "BOTH the 15s and 60s jerk confirm each other (both curvature "
        "breaks in the same direction), the consensus across timescales "
        "marks a mature, multi-horizon regime break -- market makers "
        "changed quoting behavior at both the 15-second and 60-second "
        "cadences simultaneously, which is a higher-confidence signal than "
        "a single-timescale break. The product form (fast jerk x slow "
        "magnitude) ensures the signal scales with confirmation strength "
        "on both scales. Rows where the two timescales disagree are "
        "exactly zero: conflicting curvature breaks are treated as noise "
        "(the fast and slow quoting processes are fighting, not "
        "confirming). This is sparser and more selective than the bare "
        "oir_zjerk_extreme_15s, which fires on any 15s curvature break "
        "regardless of the 60s context."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7C family brief: jerk ts_agree (cross-timescale jerk "
        "confirmation). The sign-match gate isolates high-confidence "
        "multi-horizon curvature breaks from single-timescale noise, "
        "mirroring the zaccel_ts_agree structure on the jerk ladder."
    ),
    compute=compute,
)
