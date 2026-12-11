"""Explore-lane prototype spec (iter-003 R7A, family R7A).

ofi_30s_zvel_ts_agree: timescale CONFIRMATION gate on the ofi_30s
z-VELOCITY. Fast 15s z-velocity amplified by slow 60s z-velocity magnitude,
ONLY when both velocities agree in direction; zero on disagreement.
Weighted by |z|.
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
    z = _z(pl.col("ofi_30s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select((dz15 * dz60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_30s_zvel_ts_agree",
    mechanism=(
        "Timescale-confirmation velocity on the intermediate-window book "
        "flow: the fast 15s z-velocity of z_300(ofi_30s), amplified by "
        "the slow 60s z-velocity magnitude, emitted ONLY when both "
        "velocities agree in direction. ofi_30s averages order-book-"
        "delta flow over half a minute -- the resolution where informed "
        "passive programs operate. Velocity (first derivative dz) "
        "measures the speed of the 30s flow regime; agreement between "
        "15s and 60s velocities means the short-burst and minute-scale "
        "flow programs are committing book-delta in the same direction "
        "at compatible speeds -- coordinated multi-snapshot persistence "
        "rather than a single-window spike. The |z| weight confines the "
        "signal to stretched flow regimes. Disagreement rows are "
        "exactly zero: opposing flow speeds across timescales are noise. "
        "Distinct from ofi_30s_zaccel_ts_agree (R7A sibling, the "
        "2nd-derivative version): acceleration isolates changing flow "
        "velocity; velocity isolates coordinated flow direction at both "
        "scales. A 30s flow regime can exhibit matched velocities "
        "without accelerating (steady coordinated book-delta), an event "
        "class distinct from curvature confirmation."
    ),
    info_set="ofi_30s (batch-2 wishlist)",
    inspiration=(
        "iter-003 R7A family brief direction 2: extend the ts_agree gate "
        "from z-acceleration to z-VELOCITY on the ofi_30s base. The 30s "
        "intermediate window is an underused substrate; testing "
        "velocity-confirmation here probes whether coordinated "
        "multi-horizon book-flow is a distinct signal from curvature."
    ),
    compute=compute,
)
