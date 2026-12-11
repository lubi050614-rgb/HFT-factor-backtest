"""Explore-lane prototype spec (iter-003 R11, family R11A).

oir_fbi_zvel_mismatch_dur_w_oir_abs: conviction-scaled form of the admitted
oir_fbi_zvel_mismatch_dur -- the signed touch-vs-deep velocity-split
duration weighted continuously by |z_300(oir)|, with no discrete cutoff.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """signed mismatch share scaled by |z_300(oir)|; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    mm = (vo.sign() != vf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_dur_w_oir_abs",
    mechanism=(
        "Conviction-scaled layer decoupling: the admitted touch-vs-deep "
        "velocity-split duration (signed by the touch velocity) multiplied "
        "by |z_300(oir)| with NO discrete cutoff. The economic claim is "
        "the same as the parent -- a sustained touch-vs-deep velocity "
        "split resolves in the direction the executable touch is racing "
        "-- but the resolution conviction should scale continuously with "
        "how tilted the quoting regime is: weak-regime splits still carry "
        "some information and are retained, while extreme-regime splits "
        "dominate the signal by weight rather than by exclusion. This "
        "complements the batch's hard-gated sibling, which throws away "
        "everything below 1.5 sigma; predicted positive RankIC across "
        "15-900s like the parent."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 2: oir-extremity WEIGHTING variant "
        "of the admitted oir_fbi_zvel_mismatch_dur (+0.1187 at 15s, all 5 "
        "horizons); continuous scaling instead of a discrete gate."
    ),
    compute=compute,
)
