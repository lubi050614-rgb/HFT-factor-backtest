"""Explore-lane prototype spec (iter-003 R8, family R8A).

ltns_vel_accel_div_15s: velocity-over-acceleration DOMINANCE ratio on the
signed large-trade footprint. z(15s z-velocity of z_300(ltns)) divided by
(1 + |z(15s z-acceleration)|): large when the institutional-flow velocity
is extreme but its curvature fuel has faded -- a whale program coasting
toward completion.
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
    """z(dz) / (1 + |z(d2z)|) on the whale-footprint regime; warm-up null.

    Denominator >= 1.0 so the ratio is bounded; maximal when the velocity
    z is extreme while the acceleration z is near zero.
    """
    z_e = _z(pl.col("large_trade_net_share_60s"), W)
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
    name="ltns_vel_accel_div_15s",
    mechanism=(
        "Institutional program coasting without fuel: the z of the 15s "
        "z-velocity of z_300(large_trade_net_share_60s) divided by (1 + "
        "|z of its 15s z-acceleration|). ltns carries the signed net "
        "share of the largest ~10% of prints -- the whale footprint. "
        "The velocity of its z-regime says how fast the institutional "
        "direction is building or unwinding; the acceleration says "
        "whether that motion is still being actively pushed. When the "
        "velocity regime reads extreme but the acceleration regime has "
        "faded toward zero (denominator ~1), the whale flow is COASTING "
        "at an extreme: large prints keep arriving one-sidedly but the "
        "execution tempo is no longer ramping -- the signature of a "
        "program near completion. Exhausted institutional flow leaves "
        "the price impact it already made unsupported, so the signed "
        "direction tends to stall or revert at 15-60s; when the "
        "acceleration is still strong (denominator grows) the program "
        "is mid-execution and the ratio is correctly shrunk. Sign "
        "carried by the velocity. Distinct from the round-5 "
        "ltns_zvel_div_60s (OOS-collapsed; that was level-minus-60s-"
        "velocity signed difference, an overextension-vs-fade object "
        "over a 60s window): here the acceleration enters the "
        "DENOMINATOR at 15s resolution, isolating velocity-dominant-"
        "over-faded-curvature -- the exhaustion question, the live "
        "round-6 division form on the one base (large-trade state) that "
        "round-5 confirmed carries z-vs-derivative signal."
    ),
    info_set="large_trade_net_share_60s (batch-2)",
    inspiration=(
        "iter-003 R8A family brief direction 2: informed-flow size regime "
        "via the vel_accel_div exhaustion form -- the round-6 winning "
        "division template applied to the institutional-footprint base."
    ),
    compute=compute,
)
