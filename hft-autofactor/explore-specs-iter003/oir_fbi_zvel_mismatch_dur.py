"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_fbi_zvel_mismatch_dur: trailing 300s SHARE of rows where the touch
(oir) z-velocity sign and the full-book (fbi) z-velocity sign DISAGREE,
signed by the touch direction -- sustained touch-vs-deep velocity split.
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
    """sign(touch vel) x share of touch-vs-deep velocity sign mismatch."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    mm = (vo.sign() != vf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_dur",
    mechanism=(
        "Sustained touch-vs-deep velocity split: the trailing-300s SHARE of "
        "rows where the executable touch z-velocity (oir z diff 5) and the "
        "full-book z-velocity (fbi z diff 5) point in opposite directions, "
        "signed by the touch velocity. When the tradeable tip is migrating one "
        "way while the deep queue rebuilds the other way for minutes, the "
        "book's layers are genuinely decoupled: one is committed, the other is "
        "posturing. The executable touch is the costliest layer to maintain and "
        "leads resolution, so the mismatch resolves in the direction the touch "
        "is racing. This ports the admitted premium_conc_mismatch_dur "
        "duration/share recipe onto the intra-book touch-vs-deep velocity pair, "
        "and is distinct from the admitted oir_fbi_zvel_diff_15s (which measures "
        "the instantaneous velocity GAP magnitude): here we measure how "
        "PERSISTENTLY the two velocity signs disagree. Share form: instantaneous "
        "opposition is noise, multi-minute opposition is a regime. Predicted "
        "positive RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10C family brief: porting the admitted cross-layer sign-"
        "mismatch duration recipe to the touch (oir) vs full-book (fbi) "
        "z-velocity pair, signed by the executable touch layer."
    ),
    compute=compute,
)
