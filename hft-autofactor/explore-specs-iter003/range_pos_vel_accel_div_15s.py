"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_pos_vel_accel_div_15s: velocity-over-acceleration EXHAUSTION ratio on
the anchored day-range position: z(15s z-velocity) divided by
(1 + |z(15s z-acceleration)|). Fires when position is still moving fast
through the envelope while its curvature fuel has faded -- an untended
coast toward (or away from) the day's anchor zones.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity and acceleration
EPS = 1e-12


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """dz / (1 + |d2z|): velocity dominance over faded acceleration.

    Denominator >= 1.0 so the ratio is bounded; maximal when the position's
    z-velocity is extreme while its z-acceleration has gone flat. Warm-up
    rows null.
    """
    z_e = _z(_range_pos(), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    return part.select(
        (dz_e / (1.0 + d2z_e.abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_accel_div_15s",
    mechanism=(
        "Exhaustion ratio of anchored-envelope travel: the 15s z-velocity "
        "of the day-range position's trailing-300s regime z, divided by "
        "(1 + |its 15s z-acceleration|). The round-6 discovery on touch "
        "imbalance was that velocity divided by curvature fuel isolates "
        "COASTING moves: price still migrating through the day's envelope "
        "at speed, but with no fresh acceleration (no new one-sided "
        "commitment) behind the move. A coast toward the day-high anchor "
        "without fresh curvature is exactly the stop-zone approach that "
        "the round-1 level factor's negative IC punished -- the move is "
        "untended and drifts back; a coast away from the anchor with "
        "faded acceleration marks reversion already running on inertia. "
        "When the acceleration is still active (denominator grows), a "
        "curvature event is refueling the travel and the ratio shrinks. "
        "Sign carried by the velocity. Structurally distinct from the "
        "round-2-dead plain position delta (no normalization, no curvature "
        "conditioning) and from raw price acceleration (this measures "
        "progress THROUGH the anchored range, not returns)."
    ),
    info_set="mid_px",
    inspiration=(
        "iter-003 R8C family brief direction 1 (range-position dynamics); "
        "round-6 vel_accel_div form (oir_vel_accel_div_15s IC +0.175) and "
        "round-7 vel_jerk_div successor generalized to the anchoring base; "
        "plain position deltas died IS-dead in round 2."
    ),
    compute=compute,
)
