"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_ofi_agree_dur: trailing 300s SHARE of rows where the resting oir z-sign
and the live ofi_15s z-sign AGREE, signed by the order-flow direction --
sustained dual-flow agreement is the continuation regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x trailing share of oir-vs-ofi sign AGREEMENT."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (zo.sign() == zf.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_agree_dur",
    mechanism=(
        "Sustained dual-flow agreement is the continuation regime: the trailing-"
        "300s SHARE of rows where the resting oir z-sign and the live ofi_15s "
        "z-sign AGREE, signed by the order-flow direction. Where the mismatch "
        "sibling flags stale quotes against live flow, this is its complement: "
        "when resting interest and incoming order flow have pointed the same way "
        "for minutes, demand is stacked on both the posted book AND the live "
        "stream at once -- committed, mutually reinforcing pressure that "
        "continues rather than resolves. The agreement share is high exactly in "
        "trend regimes and low in chop, so signing it by live flow direction "
        "yields a regime-weighted momentum/continuation signal. This is the "
        "agree-vs-mismatch flip of oir_ofi_mismatch_dur (same pair, opposite "
        "share), so the two partition the sample and own opposite economics. "
        "Predicted POSITIVE RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: agree-vs-mismatch flip of the resting-vs-"
        "live duration recipe -- sustained dual-flow AGREEMENT share signed by "
        "the fast layer as the continuation regime."
    ),
    compute=compute,
)
