"""Explore-lane prototype spec (iter-003 R8, family R8C).

dist_high_zvel_ts_agree: timescale-confirmation gate on the approach /
retreat speed relative to the DAY HIGH: 15s z-velocity of the bps distance
to the intraday high, emitted only when the 60s z-velocity agrees in sign,
amplified by the 60s magnitude. Multi-horizon breakout-pressure consensus.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG15 = 5  # 5 x 3s rows = 15s velocity
LAG60 = 20  # 20 x 3s rows = 60s velocity


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v15 * |v60| when sign(v15)==sign(v60), else 0; warm-up rows null.

    Velocities are of z_300(bps distance from mid up to the running day
    high): negative consensus values = coordinated APPROACH of the day
    high, positive = coordinated retreat.
    """
    mid = pl.col("mid_px")
    dist_bps = (mid.cum_max() - mid) / mid * 1e4
    z = _z(dist_bps, W)
    v15 = z - z.shift(LAG15)
    v60 = z - z.shift(LAG60)
    agree = (v15.sign() == v60.sign()).cast(pl.Float64)
    return part.select((v15 * v60.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dist_high_zvel_ts_agree",
    mechanism=(
        "Consensus speed of approach to the day-high anchor. The distance "
        "from mid up to the running intraday high (in bps) is the direct "
        "measure of breakout pressure: zero at the anchor, growing as "
        "price retreats from it. Its trailing-300s z says how UNUSUAL the "
        "current separation is versus the recent regime; the z-VELOCITY "
        "says whether that separation is building or closing. A 15s "
        "closing of the distance corroborated by the 60s closing (sign "
        "agreement, product amplification) is a multi-horizon approach "
        "into the day-high stop cluster: buy stops resting above the high "
        "are breakout fuel, and market participants accelerate into the "
        "level when they intend to take it. A single-scale approach "
        "without corroboration is a probe and is zeroed. The bps distance "
        "carries RANGE SCALE that the pure [0,1] position ratio divides "
        "out: on a wide-range day the same ratio-progress is a much "
        "larger bps approach, and the z-normalized velocity keeps both "
        "comparable. Retreat consensus (positive values) is the mirror: "
        "coordinated rejection off the high already in progress. The IC "
        "sign adjudicates breakout continuation vs stop-zone rejection, "
        "the same dichotomy that gave mid_day_range_pos its round-1 "
        "negative IC."
    ),
    info_set="mid_px",
    inspiration=(
        "iter-003 R8C family brief direction 2 (distance-to-high/low "
        "dynamics: breakout pressure / rejection); breakout mechanics and "
        "stop clusters at prior highs (anchoring, Tversky & Kahneman "
        "1974); ts_agree gate per round-6/7 live templates. Velocity of "
        "the bps distance instead of the dead plain position delta."
    ),
    compute=compute,
)
