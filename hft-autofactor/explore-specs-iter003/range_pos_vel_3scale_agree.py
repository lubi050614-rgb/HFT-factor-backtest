"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_3scale_agree: 3-SCALE consensus on envelope-travel velocity
with touch confirmation: the 15s range-position velocity emitted only when
the 60s and 300s position velocities AND oir all share its sign, amplified
by the slow-scale magnitudes and |oir|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
LAG60 = 20   # 20 x 3s rows = 60s velocity
LAG300 = 100  # 100 x 3s rows = 300s velocity
EPS = 1e-12  # below this day-range the position is undefined (flat day)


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
    """v15 * |v60| * |v300| * |oir| when all four signs agree; else 0.

    Warm-up rows null (the 300s velocity needs ~100 rows; nulls propagate
    through the sign match).
    """
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    v60 = pos.diff(LAG60)
    v300 = pos.diff(LAG300)
    flow = pl.col("oir")
    agree4 = (
        (v15.sign() == v60.sign())
        & (v60.sign() == v300.sign())
        & (v300.sign() == flow.sign())
    ).cast(pl.Float64)
    return part.select(
        (v15 * v60.abs() * v300.abs() * flow.abs() * agree4).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_3scale_agree",
    mechanism=(
        "Three-scale consensus envelope travel confirmed by the touch: the "
        "15s range-position velocity emitted only when the 60s AND 300s "
        "position velocities share its sign AND the touch imbalance leans "
        "the same way, scaled by the slow-velocity magnitudes and |oir|. "
        "Round 8's 2-scale ts_agree version (15s x 60s position velocity) "
        "was admitted; round 7 showed 3-scale consensus strictly sharper "
        "than 2-scale on the zaccel family (adding the 300s anchor filters "
        "events the slow allocator layer does not corroborate). Applied to "
        "anchored travel: position migrating through the day's envelope at "
        "scalper, market-maker AND allocator speeds simultaneously, with "
        "the touch confirming, is the deepest multi-horizon commitment "
        "state -- stop-cascade continuation candidate on the upside, "
        "capitulation on the downside. Any scale disagreeing (single-scale "
        "stop-probes, counter-trend wobbles) is exactly zero. The bounded "
        "position base keeps the score range-normalized and distinct from "
        "linear momentum columns."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 13: 3-scale velocity "
        "confirmation with touch sign; round-7 3-scale-beats-2-scale "
        "lesson and the admitted round-8 range_pos_vel_ts_agree parent."
    ),
    compute=compute,
)
