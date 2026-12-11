"""Explore-lane prototype spec (iter-003 R11, family R11A).

oir_fbi_zvel_mismatch_dur_x_fbi_extreme1p5: deep-commitment form of the
admitted oir_fbi_zvel_mismatch_dur -- the signed touch-vs-deep velocity-split
duration emitted only when the DEEP regime is extreme (|z_300(fbi)| >= 1.5).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5    # 5 x 3s rows = 15s velocity lookback
EXT = 1.5  # deep-regime extremity threshold (in z units)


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
    """signed mismatch share, exact-0.0 unless |z_300(fbi)| >= 1.5."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    mm = (vo.sign() != vf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    ext = (zf.abs() >= EXT).cast(pl.Float64)
    return part.select((share * vo.sign() * ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_dur_x_fbi_extreme1p5",
    mechanism=(
        "Deep-commitment layer decoupling: the admitted touch-vs-deep "
        "velocity-split duration (signed by the touch velocity) emitted "
        "ONLY when the DEEP layer's own regime is extreme, |z_300(fbi)| "
        ">= 1.5, else exactly zero. The claim differs from the "
        "touch-extremity sibling: a velocity split is most informative "
        "when the deep queue is strongly committed one way and the "
        "executable touch persistently races the OTHER way, because the "
        "deep side then holds a large, visible position it is failing to "
        "propagate -- the costliest conflict in the book. The touch is "
        "the layer that pays to maintain its stance, so the standoff "
        "resolves in the touch's direction; predicted positive RankIC "
        "(same direction as the admitted parent) over 15-300s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 2: third regime form of the "
        "admitted oir_fbi_zvel_mismatch_dur, moving the extremity gate to "
        "the deep (fbi) layer -- a different economic claim than gating "
        "on touch-regime extremity."
    ),
    compute=compute,
)
