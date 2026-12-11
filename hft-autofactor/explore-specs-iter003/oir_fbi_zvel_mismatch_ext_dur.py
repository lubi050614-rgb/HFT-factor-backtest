"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_fbi_zvel_mismatch_ext_dur: extremity-weighted touch-vs-deep velocity
mismatch duration -- the trailing-300s share weighted by the SQUARED
magnitude of the more extreme velocity layer, signed by the touch velocity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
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
    """sign(touch vel) x conviction-weighted touch-vs-deep mismatch share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    mm = (vo.sign() != vf.sign()).cast(pl.Float64)
    # squared extremity weight: tail conviction episodes dominate the average
    wmax = pl.max_horizontal(vo.abs(), vf.abs()) ** 2
    num = (mm * wmax).rolling_mean(window_size=W, min_samples=W)
    den = wmax.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_ext_dur",
    mechanism=(
        "Conviction-concentrated touch-vs-deep velocity split: the same "
        "mismatch indicator as the admitted oir_fbi_zvel_mismatch_dur (oir "
        "z-velocity sign vs full-book z-velocity sign), but the trailing-"
        "300s share is weighted by the SQUARED magnitude of the faster-"
        "racing layer on each row (Herfindahl-style conviction "
        "concentration). The plain parent treats a barely-opposed drift the "
        "same as a violent counter-migration; this reweighting concentrates "
        "the average quadratically on the episodes where one book layer is "
        "moving hard against the other -- genuine decoupling with "
        "conviction, not sign noise around zero. Resolution still follows "
        "the executable touch that is costliest to maintain, so the value "
        "keeps the touch-velocity sign. Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11B direction 4: extremity-weighted slow-layer extension "
        "of the admitted round-10 oir_fbi_zvel_mismatch_dur (+0.1187@15s, "
        "5/5 horizons) -- mismatch share weighted by the squared magnitude "
        "of the more extreme velocity layer."
    ),
    compute=compute,
)
