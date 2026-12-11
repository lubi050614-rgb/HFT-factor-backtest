"""Explore-lane prototype spec (iter-003 R12, family R12D).

dev_open_vel_x_wdiz_agree_15s: whole-book-confirmed open-anchor stretch
velocity: the 30s velocity of deviation-from-open (bps) emitted only when
z_300(wdi) -- the 5-level depth-imbalance regime -- points the same way,
weighted by the regime extremity. Premium-free.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG30 = 10   # 10 x 3s rows = 30s velocity


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30(dev) * |z_300(wdi)| gated on sign agree, else 0; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zw = _z(pl.col("wdi"), W)
    agree = (v30.sign() == zw.sign()).cast(pl.Float64)
    return part.select((v30 * zw.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_wdiz_agree_15s",
    mechanism=(
        "Whole-book-confirmed open-anchor stretch: the 30s velocity of the "
        "deviation from the opening consensus (bps) emitted only when the "
        "trailing-300s 5-level depth-imbalance regime z_300(wdi) leans the "
        "same way, weighted by the regime extremity. The admitted dev-open "
        "cells use the top-of-book oir lens; wdi widens the confirming "
        "book to all five visible levels, testing whether deep-book "
        "imbalance carries confirmation of the stretch that the touch "
        "alone does not. A stretch from the open still widening while the "
        "entire visible book stacks the same way is demand stacked behind "
        "the move (continuation); conflict rows are exactly zero. Honest "
        "risk: wdi is a known 0.86-0.90 oir surrogate, so a dedup kill "
        "against the admitted oir cell is the likely failure mode -- the "
        "stated falsifier. Predicted positive RankIC at 15-300s."
    ),
    info_set="mid_px, open_px, wdi",
    inspiration=(
        "iter-003 R12D brief direction 10: premium-free anchor extension -- "
        "whole-book (wdi) confirmation of the open-anchor stretch velocity."
    ),
    compute=compute,
)
