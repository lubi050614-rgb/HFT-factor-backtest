"""Explore-lane prototype spec (iter-003 R8, family R8C).

dev_open_vel_accel_div_15s: velocity-over-acceleration EXHAUSTION ratio on
the open-anchor stretch: z(15s z-velocity of z_600(open-deviation)) divided
by (1 + |z-acceleration|). Coasting stretch with faded curvature fuel --
overextension running on inertia away from (or back toward) the open.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W_Z = 200  # 200 x 3s rows = 600s trailing z window (slow anchor regime)
LAG = 5    # 5 x 3s rows = 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """dz / (1 + |d2z|): velocity dominance over faded acceleration.

    Denominator >= 1.0 so the ratio is bounded. Warm-up rows null (~600s
    z window plus two 15s lags).
    """
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W_Z)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    return part.select((dz / (1.0 + d2z.abs())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_accel_div_15s",
    mechanism=(
        "Exhaustion ratio of the open-anchor stretch: the 15s z-velocity "
        "of z_600(open-deviation) divided by (1 + |its 15s z-"
        "acceleration|). The round-6 lesson on touch imbalance was that "
        "velocity divided by curvature fuel isolates moves that are "
        "coasting without fresh commitment. Applied to the opening "
        "anchor: a stretch from the open still widening fast while the "
        "acceleration has gone flat is drift running on INERTIA -- no "
        "fresh one-sided pressure is rebuilding the deviation regime, "
        "which is exactly the overextension state where anchor reversion "
        "(the documented pull back toward open-referenced fair value, "
        "where ETF arbitrage and execution benchmarks quote) gains the "
        "edge. Conversely a negative ratio with faded acceleration marks "
        "reversion toward the open already coasting. When curvature is "
        "still active the denominator grows and the ratio shrinks: a "
        "fresh commitment event is present, so exhaustion is not yet "
        "the read. The 600s z window anchors the regime on the session "
        "scale (not the 300s used by the round-3 open_dev z factor that "
        "dedup-collapsed into the rolling range position), keeping the "
        "base a slow session-state lens."
    ),
    info_set="mid_px, open_px",
    inspiration=(
        "iter-003 R8C family brief direction 3 (open-deviation momentum "
        "dynamics); round-6 vel_accel_div division form (live on oir) "
        "generalized to the anchor stretch; round-3 dedup death of "
        "dev_open_z_300s (rho 0.901 vs mid_roll_range_pos_300s) argued "
        "for the slower 600s regime window and a derivative form."
    ),
    compute=compute,
)
