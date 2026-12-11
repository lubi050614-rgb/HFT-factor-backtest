"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_x_oir_div_15s: the CONFLICT cell on the range-position anchor:
15s range-position velocity weighted by |oir|, emitted ONLY when the two
signs DISAGREE (price traveling against the touch), exactly zero on
agreement. Exhaustion-fade partition of the round-8 champion's sample.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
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
    """v15 * |oir| * (sign(v15) != sign(oir)); warm-up rows null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("oir")
    div = (v15.sign() != flow.sign()).cast(pl.Float64)
    return part.select((v15 * flow.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_oir_div_15s",
    mechanism=(
        "Unsupported envelope travel -- price running AGAINST the touch: "
        "the 15s range-position velocity weighted by |oir|, emitted ONLY "
        "when the two signs disagree. Position rising while the top-of-book "
        "is OFFER-heavy (or falling while BID-heavy) is travel without "
        "quoting support: a stop-probe, a thin-quote wobble, or exhaustion "
        "of the pushing side, and market makers rebuilding against the move "
        "are positioned to fade it. The value carries the velocity sign, so "
        "the fade expectation implies a NEGATIVE RankIC of its own sign at "
        "15-60s (reversion toward the touch-implied direction). Agreement "
        "rows are exactly zero: they are the continuation cell the admitted "
        "range_pos_vel_oir_agree_15s already scores. The two specs PARTITION "
        "the sample (disjoint row sets), mirroring the round-8 "
        "premium_vel_x_oir_agree / _div pair, whose divergence cell carried "
        "the clean reversion mechanics. Distinct from the round-2-dead "
        "linear product, which mixed both cells in one symmetric score."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 7: conflict cell of the "
        "agree-gate partition; round-8 premium agree/div pair showed the "
        "divergence tail isolates the reversion mechanics."
    ),
    compute=compute,
)
