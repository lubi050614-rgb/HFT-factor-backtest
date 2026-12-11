"""Explore-lane prototype spec (iter-003 R7C, family R7C).

depth5_imb_zjerk_extreme_15s: JERK-extremity product on the 5-level depth
imbalance. The 3rd difference of z (15s jerk) weighted by |z|. Extends
jerk_extreme to the multi-level book base: captures abrupt curvature breaks
in the broader queue regime (5 levels deep vs oir's top-of-book-only).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _depth5_imb() -> pl.Expr:
    """Flat-weighted top-5 imbalance: (db5 - da5) / (sum); null if empty."""
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    den = db + da
    return (
        pl.when(den > 0.0)
        .then((db - da) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * |z| where d3z = 15s jerk of z (diff of the acceleration).

    Warm-up rows null (z warm-up propagates through three shifts).
    """
    z = _z(_depth5_imb(), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    return part.select((d3z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="depth5_imb_zjerk_extreme_15s",
    mechanism=(
        "Jerk-weighted multi-level queue stretch: the 15s jerk of "
        "z_300(depth5_imb) -- the 3rd difference, the change rate of the "
        "acceleration -- weighted by |z|. depth5_imb is the 5-level depth "
        "imbalance (broader than oir's top-of-book-only view); its z-jerk "
        "captures whether the acceleration of the multi-level queue tilt "
        "just broke -- a sudden snap from intensifying one-sided depth "
        "buildup to decelerating (or vice versa) marks a regime where "
        "market makers changed their quoting behavior across the full "
        "visible book, not just at the touch. Against an already-stretched "
        "multi-level imbalance (high |z|), the abrupt curvature break is "
        "decisive: the queue regime that was building one way just stopped "
        "or reversed its acceleration, and the broader book echoes the "
        "touch's repositioning at 15-60s. Economically distinct from "
        "oir_zjerk_extreme_15s (top-of-book only): depth5_imb captures "
        "deeper-liquidity curvature breaks that the touch alone cannot see."
    ),
    info_set="depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R7C family brief: extend jerk_extreme to the depth5_imb "
        "base. The 5-level imbalance is a broader book-state signal than "
        "oir; its jerk tests whether multi-level queue-regime curvature "
        "breaks carry incremental signal beyond the touch-only variant."
    ),
    compute=compute,
)
