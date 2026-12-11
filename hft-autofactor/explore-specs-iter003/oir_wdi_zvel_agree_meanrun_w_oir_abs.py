"""Explore-lane prototype spec (iter-003 round 15, family R15C).

oir_wdi_zvel_agree_meanrun_w_oir_abs: BASE PORT of the weighted-dur recipe
-- mean length of oir-vs-wdi z-velocity agreement episodes in the trailing
300s (visible-book internal coherence), signed by the oir velocity and
weighted by |z_300(oir)|.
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
    """sign(oir vel) x |z_300(oir)| x mean oir/wdi episode length (rows)."""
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
    return part.select((mean_run * vo.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_meanrun_w_oir_abs",
    mechanism=(
        "Base port of the champion weighted-dur recipe to the visible-book "
        "internal pair: the mean length of episodes in the trailing 300s "
        "where the touch (oir) z-velocity and the 5-level depth-weighted "
        "z-velocity point the same way, signed by the touch velocity and "
        "weighted by |z_300(oir)|. Unlike the champion pair (touch x "
        "full-book), BOTH layers here live inside the visible book -- no "
        "deep reserve layer participates -- so the episodes measure the "
        "touch and the displayed depth stack jointly committing to one "
        "direction, the purest display-side consensus the recipe can "
        "weight. Sustained visible-book coherence under a tilted regime "
        "is displayed conviction that other participants can see and "
        "trade against. Predicted positive RankIC at 15-900s; rho "
        "against the oir_fbi champion lineage and the wdi-based library "
        "factors is the primary death channel. Warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, wdi",
    inspiration=(
        "iter-003 R15C brief direction (c): weighted-dur base port -- "
        "oir x wdi zvel agreement weighted by |z_300(oir)|."
    ),
    compute=compute,
)
