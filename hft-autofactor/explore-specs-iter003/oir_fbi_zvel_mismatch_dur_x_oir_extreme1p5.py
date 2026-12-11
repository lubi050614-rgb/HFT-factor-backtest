"""Explore-lane prototype spec (iter-003 R11, family R11A).

oir_fbi_zvel_mismatch_dur_x_oir_extreme1p5: regime-concentrated form of the
admitted oir_fbi_zvel_mismatch_dur -- the signed touch-vs-deep velocity-split
duration emitted only when the touch regime is extreme (|z_300(oir)| >= 1.5).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5    # 5 x 3s rows = 15s velocity lookback
EXT = 1.5  # touch-regime extremity threshold (in z units)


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
    """signed mismatch share, exact-0.0 unless |z_300(oir)| >= 1.5."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    mm = (vo.sign() != vf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    ext = (zo.abs() >= EXT).cast(pl.Float64)
    return part.select((share * vo.sign() * ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_dur_x_oir_extreme1p5",
    mechanism=(
        "Regime-concentrated layer decoupling: the admitted touch-vs-deep "
        "velocity-split duration (trailing-300s share of rows whose oir and "
        "fbi z-velocity signs disagree, signed by the touch velocity) "
        "emitted ONLY when the touch regime itself is extreme, "
        "|z_300(oir)| >= 1.5, else exactly zero. Under a strongly tilted "
        "quoting regime a sustained velocity disagreement is a decisive "
        "decoupling -- the executable tip is committed to a direction the "
        "deep queue refuses, and the costly-to-maintain touch leads "
        "resolution. Under a moderate regime the same sign-mismatch is "
        "mostly layer churn with no committed side. Concentrating on "
        "extreme-regime episodes should preserve the parent's positive "
        "direction (value predicts continuation in the touch-velocity "
        "direction) at 15-900s while raising per-row conviction."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 2: oir-extremity gate on the "
        "admitted R10C oir_fbi_zvel_mismatch_dur (+0.1187 at 15s, all 5 "
        "horizons); 1.5-sigma threshold per the round-6 lesson that 1.5 "
        "lives while 3.0 dies."
    ),
    compute=compute,
)
