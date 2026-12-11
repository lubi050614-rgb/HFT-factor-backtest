"""Explore-lane prototype spec (iter-003 R8, family R8A).

trade_gap_vel_accel_div_15s: velocity-over-acceleration DOMINANCE ratio on
the inter-trade gap (liquidity-vacuum) regime. z(15s z-velocity of
z_300(log1p trade_gap_ms)) divided by (1 + |z(15s z-acceleration)|): large
when the tape-state transition velocity is extreme but its curvature fuel
has faded -- a coasting vacuum/burst about to resolve.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(dz) / (1 + |z(d2z)|) on the tape-silence regime; warm-up null.

    Denominator >= 1.0 so the ratio is bounded; maximal when the silence
    velocity z is extreme while the acceleration z is near zero.
    """
    z_e = _z(pl.col("trade_gap_ms").log1p(), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(dz_e.alias("_dz"), d2z_e.alias("_d2z"))
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="trade_gap_vel_accel_div_15s",
    mechanism=(
        "Tape-silence transition coasting without fuel: the z of the 15s "
        "z-velocity of z_300(log1p trade_gap_ms) divided by (1 + |z of "
        "its 15s z-acceleration|). trade_gap_ms measures the time since "
        "the last trade; its regime velocity says how fast the tape is "
        "going quiet (vacuum building) or waking up (executions "
        "resuming), while the acceleration says whether that transition "
        "is still being pushed. When the velocity regime reads extreme "
        "but the acceleration regime has faded toward zero (denominator "
        "~1), the tape-state transition is COASTING: the vacuum keeps "
        "deepening (or the burst keeps running) with no fresh curvature "
        "behind it -- a stretched, untended tape state whose resolution "
        "tends to be abrupt and directional (the first print into a "
        "vacuum moves price disproportionately; an unsupported burst "
        "stalls and reverts). When the acceleration is still strong, "
        "the denominator grows and SHRINKS the ratio, correctly "
        "demoting transitions that are still actively fueled. Sign "
        "carried by the velocity: positive = coasting into silence, "
        "negative = coasting out of it. The division form was the live "
        "round-6 discovery on book-imbalance bases (velocity outpacing "
        "its faded curvature beats co-intensification); this ports the "
        "exhaustion question to the time-domain liquidity-vacuum base."
    ),
    info_set="trade_gap_ms (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 3: trade_gap_ms dynamics via "
        "the vel_accel_div exhaustion form -- the round-6 winning "
        "division template applied to the tape-silence base."
    ),
    compute=compute,
)
