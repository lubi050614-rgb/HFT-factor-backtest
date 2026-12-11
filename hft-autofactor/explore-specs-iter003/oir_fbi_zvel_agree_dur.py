"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_fbi_zvel_agree_dur: trailing 300s SHARE of rows where the touch (oir)
z-velocity sign and the full-book (fbi) z-velocity sign AGREE, signed by the
touch direction -- sustained two-layer book coherence is continuation.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x trailing share of touch-vs-deep velocity agreement."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    agree = (vo.sign() == vf.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_dur",
    mechanism=(
        "Sustained two-layer book coherence is the continuation regime: the "
        "trailing-300s SHARE of rows where the touch z-velocity (oir z diff "
        "5) and the full-book z-velocity (fbi z diff 5) point the SAME way, "
        "signed by the touch velocity. This is the agree-vs-mismatch flip of "
        "the admitted oir_fbi_zvel_mismatch_dur -- the two partition the "
        "sample and own opposite economics. When the tradeable tip and the "
        "deep queue have been migrating together for minutes, the whole book "
        "is committed in one direction at once: no posturing layer, no split "
        "to resolve, so the coherent migration continues rather than "
        "mean-reverting. High agreement share signed by the touch direction "
        "is therefore a regime-weighted continuation signal, complementary "
        "to the mismatch sibling's resolution-fade logic. Predicted POSITIVE "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11B direction 4: agree-twin counterpart of the admitted "
        "round-10 oir_fbi_zvel_mismatch_dur -- sustained touch/deep velocity "
        "AGREEMENT share signed by the executable touch as continuation, "
        "mirroring the oir_ofi_agree_dur recipe."
    ),
    compute=compute,
)
