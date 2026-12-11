"""Explore-lane prototype spec (iter-003 round 16, family R16C).

wdi_fbi_zvel_agree_meanrun_w_agree_max_abs: AGREE-MAX belief weight on the
all-5-horizon wdi x fbi port -- mean length of trailing-300s wdi-vs-full-
book z-velocity agreement episodes, signed by the wdi velocity and weighted
by the MAX |z_300| of the two agreeing layers.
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
    """sign(wdi vel) x max(|z_300(wdi)|, |z_300(fbi)|) x mean episode len."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    agree_max = pl.max_horizontal(zw.abs(), zb.abs())
    return part.select((mean_run * vw.sign() * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_agree_max_abs",
    mechanism=(
        "Agree-max belief weight on the all-5-horizon wdi x fbi port: the "
        "mean length of trailing-300s episodes where the 5-level depth-"
        "weighted z-velocity and the full-book z-velocity point the same "
        "way, signed by the wdi velocity, weighted by the MAX |z_300| of "
        "the two layers. The R15 law: wherever a carrier has a clear "
        "dissent structure, agree_max weighting wins (two patricides at "
        "rho 0.9989/0.9984). The wdi x fbi pair HAS dissent structure "
        "-- visible depth and whole-book reserve can migrate opposite "
        "ways, which is exactly the divergence this port's gate tracks -- "
        "and agree_max answers 'how HARD is the most stretched layer "
        "committed?' while the episode statistic answers how long both "
        "layers moved together. A long depth-vs-reserve coherence run "
        "while the dominant layer sits far out on its tail is maximal "
        "depth conviction; a run with both layers near neutral is "
        "directionless chop the weight suppresses. Predicted positive "
        "RankIC at 15-900s; rho against the admitted w_wdi_abs parent "
        "(agree_max lower-bounds it) is the primary death channel. "
        "Warm-up null, never zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R16C brief direction 5c: wdi_fbi port variants -- "
        "agree_max weighting on the admitted meanrun carrier."
    ),
    compute=compute,
)
