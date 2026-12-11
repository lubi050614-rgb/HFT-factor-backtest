"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_accel_x_oir_agree_15s: ACCELERATION of the day-range position
under the touch agreement gate: the 15s second-difference of range position
emitted only when oir points the same way, amplified by |oir|. Curvature of
envelope travel confirmed by quoting intent.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s step for velocity and acceleration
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
    """a15 * |oir| when sign(a15)==sign(oir), else 0; warm-up rows null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    a15 = v15.diff(LAG15)
    flow = pl.col("oir")
    agree = (a15.sign() == flow.sign()).cast(pl.Float64)
    return part.select((a15 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_agree_15s",
    mechanism=(
        "Touch-confirmed curvature of envelope travel: the 15s acceleration "
        "(second difference) of the day-range position, emitted only when "
        "the touch imbalance leans the same way, weighted by |oir|. Round 8 "
        "proved the agree-gated VELOCITY of range position alive; this is "
        "the derivative step further. Position accelerating WITH a "
        "bid-heavy touch is a convex, quote-led commitment into the day's "
        "upper anchor zone -- informed participants pushing harder as they "
        "approach stops -- while deceleration against the touch is zeroed "
        "here. Curvature isolates fresh commitment from coasting: a "
        "constant-speed approach scores zero acceleration, so only "
        "intensifying (or collapsing) envelope travel fires. Round-6/7 "
        "established z-acceleration templates as the richest family; this "
        "applies the acceleration question directly on the bounded "
        "position series with the live flow gate instead of a z-regime "
        "self-gate."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 5: acceleration under "
        "agreement on the position base; round-8 live velocity gate "
        "extended one derivative step, round-6/7 zaccel template logic."
    ),
    compute=compute,
)
