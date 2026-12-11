"""Explore-lane prototype spec (iter-003 round 16, family R16A).

oir_fbi_zvel_agree_spell_w_spreadz_abs: LIQUIDITY-STATE belief weight on
the champion spell-age carrier -- the live length of the current unbroken
touch/deep velocity-agreement episode, signed by the touch velocity and
weighted by |z_300(quoted_spread_ticks)| (the R15 champion in spell form
gets the live spread-z axis).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG = 5            # 5 x 3s rows = 15s velocity lookback
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(touch vel) x |spread z| x current oir/fbi agree spell (rows)."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((spell * vo.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_spell_w_spreadz_abs",
    mechanism=(
        "Liquidity-state belief weight on the R15 champion spell-age "
        "carrier: the number of consecutive 3s rows the touch (oir) and "
        "deep (full-book) z-velocities have pointed the same way "
        "WITHOUT INTERRUPTION right now, signed by the touch velocity "
        "and weighted by |z_300(quoted_spread_ticks)| instead of "
        "|z_300(oir)|; zero outside an active agreement episode; warm-"
        "up null. The champion spell (w_oir_abs, +0.1519@15s, t 33.75) "
        "and the admitted spread-z meanrun composite are the two live "
        "ends of the lineage; this composes them. A two-layer "
        "coherence actively lengthening under an UNUSUAL spread state "
        "is non-routine conviction: wide quotes mark a quoter holding "
        "the tilted book while paying adverse selection, tight quotes "
        "mark urgency to trade through it, and each additional unbroken "
        "row under that state adds fresh evidence. Predicted POSITIVE "
        "RankIC at 15-900s; rho against the w_oir_abs spell champion "
        "and the spread-z meanrun parent is the primary death channel."
    ),
    info_set="ts_ms, oir, total_bid_vol, total_ask_vol, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16A brief: the champion oir_fbi spell-age carrier "
        "composed with the live spread-z weighting axis (its meanrun "
        "analog was admitted at ret 1.25)."
    ),
    compute=compute,
)
