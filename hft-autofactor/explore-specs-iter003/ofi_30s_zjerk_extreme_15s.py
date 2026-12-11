"""Explore-lane prototype spec (iter-003 R7C, family R7C).

ofi_30s_zjerk_extreme_15s: JERK-extremity product on the 30s order-flow
imbalance. The 3rd difference of z (15s jerk) weighted by |z|. Extends
jerk_extreme to the OFI-30s base: captures abrupt curvature breaks in the
book-flow intensification pattern at 30s aggregation.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * |z| where d3z = 15s jerk of z (diff of the acceleration).

    Warm-up rows null (z warm-up propagates through three shifts).
    """
    z = _z(pl.col("ofi_30s"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    return part.select((d3z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_30s_zjerk_extreme_15s",
    mechanism=(
        "Jerk-weighted book-flow stretch: the 15s jerk of z_300(ofi_30s) -- "
        "the 3rd difference, the change rate of the acceleration -- weighted "
        "by |z|. ofi_30s is the signed qty delta entering/leaving the top of "
        "the book over 30s; its z-acceleration (d2z) measures whether the "
        "flow intensification is speeding up, and its JERK (d3z) measures "
        "whether that acceleration itself just broke -- a sudden snap from "
        "intensifying inflow to decelerating (or vice versa) marks a regime "
        "where passive liquidity providers just changed their posting "
        "cadence. Against an already-stretched flow regime (high |z|), the "
        "abrupt curvature break is decisive: a one-sided flow regime that "
        "just stopped intensifying tends to revert, while one that just "
        "started intensifying against an already-stretched baseline "
        "continues at 15-60s. Steady extreme acceleration scores ~0 here "
        "(constant d2z -> d3z~0); only curvature BREAKS fire."
    ),
    info_set="ofi_30s",
    inspiration=(
        "iter-003 R7C family brief: extend jerk_extreme to the ofi_30s "
        "base. OFI is a trade/book-flow signal (distinct from pure "
        "book-state imbalance like oir/wdi), so its jerk tests whether "
        "flow-regime curvature breaks carry incremental signal."
    ),
    compute=compute,
)
