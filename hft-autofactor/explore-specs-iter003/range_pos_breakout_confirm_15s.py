"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_breakout_confirm_15s: confirmed-vs-false breakout discriminator:
15s range-position velocity gated by oir agreement, emitted ONLY while the
position sits in the day's extreme decile (>= 0.9 or <= 0.1). Touch-backed
travel at the anchor zones vs unsupported probes into stop clusters.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5     # 5 x 3s rows = 15s velocity
EPS = 1e-12   # below this day-range the position is undefined (flat day)
HI_ZONE = 0.9  # upper extreme decile
LO_ZONE = 0.1  # lower extreme decile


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
    """v15 * |oir| * agree restricted to extreme-decile rows; else 0.

    Warm-up rows null (velocity lag); non-extreme rows exactly 0.
    """
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("oir")
    agree = (v15.sign() == flow.sign()).cast(pl.Float64)
    zone = ((pos >= HI_ZONE) | (pos <= LO_ZONE)).cast(pl.Float64)
    return part.select((v15 * flow.abs() * agree * zone).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_breakout_confirm_15s",
    mechanism=(
        "Confirmed-vs-false breakout at the anchored extremes: the round-8 "
        "champion's gated product (15s position velocity x |oir| x "
        "agreement) restricted to snapshots where the position already "
        "occupies the day's extreme decile (>= 0.9 or <= 0.1). The day-high "
        "and day-low are where stops, breakout orders and rejection limit "
        "programs cluster; behavior AT the anchor is the day's highest-"
        "stakes resolution point. Pushing INTO/FURTHER THROUGH the extreme "
        "with a same-direction touch is a quote-backed genuine breakout "
        "(stop-cascade continuation); the same probe with an opposite touch "
        "is zeroed here as a false breakout destined for rejection. "
        "Mid-range rows are exactly zero: the question only exists at the "
        "boundaries. Round 1's mid_day_range_pos showed the anchor zones "
        "carry the rejection/stop information (negative IC near extremes); "
        "this conditions the derivative on touch confirmation exactly where "
        "that information lives."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 14: breakout confirmation at "
        "the extreme decile; round-1 mid_day_range_pos anchor evidence and "
        "the round-8 champion agree gate combined at the boundary rows."
    ),
    compute=compute,
)
