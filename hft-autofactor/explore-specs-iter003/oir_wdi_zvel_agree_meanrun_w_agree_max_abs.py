"""Explore-lane prototype spec (iter-003 round 16, family R16C).

oir_wdi_zvel_agree_meanrun_w_agree_max_abs: AGREE-MAX belief weight on the
oir x wdi port -- mean length of trailing-300s oir-vs-wdi z-velocity
agreement episodes, signed by the oir velocity and weighted by the MAX
|z_300| of the two agreeing layers. Dissent structure present: wdi vs oir
can disagree.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(oir vel) x max(|z_300(oir)|, |z_300(wdi)|) x mean episode len."""
    zo = _z(pl.col("oir"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    g = (vo.sign() == vw.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    agree_max = pl.max_horizontal(zo.abs(), zw.abs())
    return part.select((mean_run * vo.sign() * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_meanrun_w_agree_max_abs",
    mechanism=(
        "Agree-max belief weight on the admitted visible-book port: the "
        "mean length of trailing-300s episodes where the touch (oir) "
        "z-velocity and the 5-level depth-weighted (wdi) z-velocity point "
        "the same way, signed by the touch velocity, weighted by the MAX "
        "|z_300| of the two layers. The R15 law: wherever a carrier has "
        "a clear dissent structure, agree_max weighting wins (two "
        "patricides at rho 0.9989/0.9984). The oir x wdi pair HAS "
        "dissent structure -- touch and depth stack can and do point "
        "opposite ways -- and agree_max answers 'how HARD is the most "
        "stretched layer committed?' while the episode statistic answers "
        "how long both layers moved together. A long coherence run while "
        "the dominant layer sits far out on its tail is maximal "
        "display-side conviction; a run with both layers near neutral is "
        "directionless chop the weight suppresses. Predicted positive "
        "RankIC at 15-900s; rho against the admitted w_oir_abs port "
        "parent (agree_max contains it as the max's lower bound) is the "
        "primary death channel. Warm-up null, never zero-filled."
    ),
    info_set="oir, wdi",
    inspiration=(
        "iter-003 R16C brief direction 4: oir_wdi port with agree_max_abs "
        "weighting -- dissent structure present: wdi vs oir can disagree."
    ),
    compute=compute,
)
