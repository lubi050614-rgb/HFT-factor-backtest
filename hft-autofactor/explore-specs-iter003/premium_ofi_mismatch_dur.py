"""Explore-lane prototype spec (iter-003 R10, family R10C).

premium_ofi_mismatch_dur: trailing 300s SHARE of rows where the premium
velocity z-sign and the live order-flow z-sign DISAGREE, signed by the
PREMIUM -- unsupported drift against live flow (fade/reversion channel).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(premium vel z) x share of premium-vs-ofi sign mismatch."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zv.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_ofi_mismatch_dur",
    mechanism=(
        "Unsupported premium drift against live order flow -- a fade channel: "
        "the trailing-300s SHARE of rows where the premium velocity z-sign and "
        "the ofi_15s z-sign disagree, signed by the PREMIUM direction. When the "
        "ETF premium has been expanding against the live order-flow stream for "
        "minutes, the displacement has no ETF-side demand fuel behind it: it is "
        "a stale-anchor/IOPV-lag artifact or a thin-quote wobble. The AP "
        "restoration trade is then one-sided and unopposed, so the premium snaps "
        "back and the ETF mid reverts AGAINST the premium's drift direction. "
        "Value carries the premium sign, hence the prediction is a NEGATIVE "
        "RankIC. This is the duration-form port of the round-8 premium-vs-flow "
        "divergence cell (premium_vel_x_oir_div, reversion) onto the live "
        "order-flow lens: rather than an instantaneous gated product, it measures "
        "how persistently the premium has been drifting against flow. Multi-minute "
        "divergence is a regime that resolves by reversion; warm-up null, never "
        "zero-filled."
    ),
    info_set="iopv_velocity, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: duration/share form of the premium-vs-flow "
        "reversion channel (extends round-8 premium_vel_x_oir_div economics to "
        "the ofi_15s lens), signed by the premium for the negative-IC fade cell."
    ),
    compute=compute,
)
