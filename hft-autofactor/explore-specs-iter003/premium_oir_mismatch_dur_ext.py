"""Explore-lane prototype spec (iter-003 R10, family R10C).

premium_oir_mismatch_dur_ext: deep sustained divergence regime -- the
premium-vs-oir mismatch share emitted ONLY when the share itself >= 0.75,
signed by the premium (maximum-conviction fade cell).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND mismatch share
THRESH = 0.75  # emit only when most of the last 5 minutes diverged


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """premium-signed mismatch share, gated on share>=0.75; else 0.0."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    mm = (zv.sign() != zo.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    gate = (share >= THRESH).cast(pl.Float64)
    return part.select((share * zv.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_oir_mismatch_dur_ext",
    mechanism=(
        "Maximum-conviction fade cell: the premium-vs-oir mismatch share (same "
        "construction as premium_oir_mismatch_dur) emitted ONLY when the share "
        "itself is >= 0.75, i.e. most of the last five minutes the premium has "
        "been drifting against the resting book; lower-divergence rows are exactly "
        "0.0. Self-gating on the duration makes this the extreme tail of the "
        "divergence regime: a premium that has been unsupported by resting interest "
        "for almost the entire trailing window is overwhelmingly a stale-anchor or "
        "thin-quote artifact, and the one-sided, unopposed AP restoration trade "
        "snaps it back hard. Value carries the premium sign, hence the prediction "
        "is a strongly NEGATIVE RankIC. This is the gated/extreme sibling of "
        "premium_oir_mismatch_dur (level form): same pair and share, but "
        "concentrated on the deepest sustained divergence where reversion "
        "conviction is highest. Warm-up null; below-threshold rows exactly zero."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R10C family brief: self-gated extreme-tail form of the "
        "premium-vs-oir divergence duration (emit only when share>=0.75) -- the "
        "maximum-conviction negative-IC fade cell."
    ),
    compute=compute,
)
