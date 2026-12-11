"""Explore-lane prototype spec (iter-003 round 14, family R14D).

oir_fbi_zvel_agree_meanrun_w_oir_abs: BELIEF-MAGNITUDE weighting of the
admitted meanrun carrier -- the mean length of touch/deep z-velocity
agreement episodes in the trailing 300s, signed by the touch velocity and
weighted by |z_300(oir)| (regime tilt strength).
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
    """sign(touch vel) x |z_300(oir)| x mean episode length (rows)."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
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
    name="oir_fbi_zvel_agree_meanrun_w_oir_abs",
    mechanism=(
        "Belief-weighted episode quality of two-layer book coherence: the "
        "admitted meanrun carrier -- mean length of touch/deep "
        "velocity-agreement episodes in the trailing 300s, signed by the "
        "touch velocity -- multiplied once more by |z_300(oir)|, the "
        "magnitude of the quoting-regime tilt. Long coherence episodes "
        "under a STRONGLY tilted resting regime are episodes backed by "
        "the largest committed inventory: the whole book agrees AND the "
        "regime itself is stretched, so continuation conviction should "
        "scale with belief magnitude; near-neutral regimes stay at "
        "reduced weight. Belief/consensus magnitude weighting on "
        "duration bases is the live weighting law (only velocity-"
        "magnitude weighting is dead), and the duration form of this "
        "weighting class was admitted on the mismatch gate in R11. "
        "Predicted positive RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R14D brief direction (b): belief-magnitude weighting on "
        "the admitted oir_fbi_zvel_agree_meanrun_300s carrier."
    ),
    compute=compute,
)
