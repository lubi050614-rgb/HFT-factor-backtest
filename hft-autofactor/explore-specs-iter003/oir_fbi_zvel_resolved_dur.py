"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_fbi_zvel_resolved_dur: trailing 300s SHARE of rows where the touch-vs-
deep velocity signs are ALIGNED now but were split within the prior 30s --
the intra-book resolution phase, signed by the touch velocity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND resolution share
LAG = 5  # 5 x 3s rows = 15s velocity lookback
K = 10   # 10 x 3s rows = 30s lookback for "recently mismatching"


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch vel) x share of just-resolved touch-vs-deep splits."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    agree = (vo.sign() == vf.sign()).cast(pl.Float64)
    mm = (1.0 - agree)
    recent_mm = mm.shift(1).rolling_max(window_size=K, min_samples=K)
    resolved = agree * recent_mm
    share = resolved.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_resolved_dur",
    mechanism=(
        "Intra-book split resolution phase: the trailing-300s SHARE of rows "
        "where the touch z-velocity (oir z diff 5) and the full-book "
        "z-velocity (fbi z diff 5) point the SAME way now, but pointed "
        "opposite ways somewhere in the prior 30s (10 rows) -- how much of "
        "the window the book spent actively re-coupling its tradeable tip "
        "with its deep queue, signed by the touch velocity. The admitted "
        "oir_fbi_zvel_mismatch_dur measures the sustained decoupled regime; "
        "this is its resolution complement. When tip and deep have just "
        "re-aligned after a minutes-long split, the direction they re-aligned "
        "into is freshly committed two-layer pressure -- both the executable "
        "queue and the deep inventory now migrate together -- and continues. "
        "Predicted positive RankIC, strongest at 15-300s while the "
        "re-alignment is fresh; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11B direction 2: disagree-to-agree resolution of the "
        "admitted round-10 oir_fbi_zvel_mismatch_dur (+0.1187@15s, 5/5 "
        "horizons) -- duration of the re-coupling phase signed by the touch."
    ),
    compute=compute,
)
