"""Explore-lane prototype spec (iter-003 R7C, family R7C).

ofi_60s_zjerk_extreme_15s: JERK-extremity product on the 60s order-flow
imbalance. The 3rd difference of z (15s jerk) weighted by |z|. Extends
jerk_extreme to the OFI-60s base (slower aggregation than ofi_30s): on a
smoother flow series the jerk captures even sharper relative curvature
breaks.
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
    z = _z(pl.col("ofi_60s"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    return part.select((d3z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_60s_zjerk_extreme_15s",
    mechanism=(
        "Jerk-weighted book-flow stretch on the 60s OFI base: the 15s jerk "
        "of z_300(ofi_60s) weighted by |z|. ofi_60s is the slower order-flow "
        "aggregation -- its z-regime is smoother than ofi_30s, so the jerk "
        "(d3z) isolates genuinely sharp curvature breaks that survive the "
        "longer aggregation window: a sudden snap in the acceleration of "
        "the 60s net order-flow regime. Because the base is smoother, a "
        "non-trivial d3z requires a LARGE and ABRUPT shift in posting "
        "behavior -- not just noise. Against an extreme flow regime "
        "(high |z|), the curvature break marks a decisive regime change in "
        "passive liquidity provision: the 60s flow that was intensifying "
        "just stopped (or one that was flat just started), and price "
        "follows at 15-300s. Steady extreme acceleration scores ~0 here "
        "(constant d2z -> d3z~0); only curvature BREAKS fire. The 60s base "
        "is economically distinct from the 30s variant: it catches "
        "lower-frequency, more persistent flow-regime breaks rather than "
        "tick-level noise."
    ),
    info_set="ofi_60s",
    inspiration=(
        "iter-003 R7C family brief: extend jerk_extreme to the ofi_60s "
        "base. The slower OFI aggregation provides a different frequency "
        "lens on flow-regime curvature breaks than ofi_30s."
    ),
    compute=compute,
)
