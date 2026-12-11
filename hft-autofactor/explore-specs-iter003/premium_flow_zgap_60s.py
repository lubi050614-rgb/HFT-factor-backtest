"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_flow_zgap_60s: premium-flow divergence as a continuous z-DIFFERENCE
-- z_300(iopv_velocity) minus z_300(ofi_60s): how far the normalized premium
velocity runs ahead of (or behind) the normalized book flow.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(iopv_velocity) - z(ofi_60s); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_60s"), W)
    return part.select((zv - zf).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_flow_zgap_60s",
    mechanism=(
        "Premium-flow overextension gap: z_300(iopv_velocity) MINUS "
        "z_300(ofi_60s), a continuous, regime-normalized measure of how "
        "far the premium is running relative to the book flow. Both legs "
        "are z-scored against the same trailing 300s window, so the "
        "difference is unit-free and symmetric. A large positive gap means "
        "the premium velocity is unusually strong for the amount of book "
        "flow present -- the ETF-vs-NAV displacement has outrun its "
        "flow fuel. Such overextended gaps are exactly the episodes where "
        "AP creation/redemption faces the best risk-reward (a wide gap to "
        "close, little opposing flow to fight), so the premium closes and "
        "the ETF mid reverts AGAINST the velocity component; a large "
        "negative gap (flow outrunning the premium) flags flow that the "
        "anchor has not acknowledged yet, also resolving toward the flow "
        "side. In both tails the value predicts NEGATIVE RankIC of its "
        "own sign at 15-300s (mean reversion of the normalized gap). "
        "Distinct from the dead R2 iopv_vel_x_ofi_z (product inside the "
        "z: that scores co-movement magnitude; the z-difference scores "
        "MISALIGNMENT) and from premium_vel_x_oir_div (sparse sign-gated "
        "product vs this continuous divergence)."
    ),
    info_set="iopv_velocity, ofi_60s",
    inspiration=(
        "iter-003 R8-B family brief direction 2: premium-flow divergence "
        "in z-difference form -- premium moving beyond what the order flow "
        "justifies."
    ),
    compute=compute,
)
