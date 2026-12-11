"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_ofi_mismatch_dur_vel: 60s CHANGE of the oir-vs-ofi mismatch share
(share.diff(20)), signed by the current ofi direction -- mismatch actively
RISING means live flow pulling away from stale quotes (regime acceleration).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mismatch share
DC = 20    # 20 x 3s rows = 60s change lookback on the mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x 60s change of oir-vs-ofi mismatch share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    dshare = share.diff(DC)
    return part.select((dshare * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_dur_vel",
    mechanism=(
        "Level-vs-change on the mismatch regime: the 60s CHANGE of the oir-vs-"
        "ofi mismatch share (trailing-300s share, then diff(20)), signed by the "
        "current order-flow direction. The level form (oir_ofi_mismatch_dur) "
        "measures how stale the resting book is relative to live flow; this "
        "measures whether that staleness is actively GROWING. A rising mismatch "
        "share means live order flow is pulling away from the stale resting "
        "quotes right now -- regime acceleration and fresh directional urgency -- "
        "while a falling share means the layers are converging. Signing the change "
        "by the current flow direction yields a regime-acceleration momentum "
        "signal: the fastest information is widening its lead over the slow layer. "
        "Ungated change form (emits a value every row after warm-up, not an "
        "event). Predicted positive RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: level-vs-change derivative of the resting-vs-"
        "live mismatch duration -- 60s change of the mismatch share signed by the "
        "current fast layer, capturing regime acceleration."
    ),
    compute=compute,
)
