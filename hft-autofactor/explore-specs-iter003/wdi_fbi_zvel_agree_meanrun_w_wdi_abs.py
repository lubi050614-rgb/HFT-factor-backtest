"""Explore-lane prototype spec (iter-003 round 15, family R15C).

wdi_fbi_zvel_agree_meanrun_w_wdi_abs: BASE PORT of the weighted-dur recipe
-- mean length of wdi-vs-full-book z-velocity agreement episodes in the
trailing 300s, signed by the wdi velocity and weighted by |z_300(wdi)|.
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
    """sign(wdi vel) x |z_300(wdi)| x mean wdi/fbi episode length (rows)."""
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
    return part.select((mean_run * vw.sign() * zw.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_wdi_abs",
    mechanism=(
        "Base port of the champion weighted-dur recipe to the second depth "
        "layer: the mean length of episodes in the trailing 300s where the "
        "5-level depth-weighted imbalance z-velocity and the full-book "
        "z-velocity point the same way, signed by the wdi velocity and "
        "weighted by |z_300(wdi)|. wdi aggregates the five visible depth "
        "levels rather than the executable touch, so this pair reads "
        "visible-depth commitments moving together with the whole-book "
        "reserve -- a distinct depth carrier from the oir (touch) base of "
        "the champion. Weighted duration beats raw meanrun and |z| "
        "weights are the live weighting class; the question is whether "
        "the recipe transfers to a new base pair or the wdi~=oir proxy "
        "relation makes it redundant. Predicted positive RankIC at "
        "15-900s; rho against the oir_fbi champion lineage via the "
        "wdi~=oir proxy is the primary death channel. Warm-up null, never "
        "zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15C brief direction (c): weighted-dur base port -- "
        "wdi x fbi zvel agreement weighted by |z_300(wdi)|."
    ),
    compute=compute,
)
