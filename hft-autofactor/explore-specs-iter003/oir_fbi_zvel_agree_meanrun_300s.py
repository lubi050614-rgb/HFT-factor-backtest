"""Explore-lane prototype spec (iter-003 R13, family R13D).

oir_fbi_zvel_agree_meanrun_300s: run-length substrate -- the MEAN length
of touch/deep velocity-agreement episodes inside the trailing 300s window
(agree rows divided by episode starts), signed by the touch velocity.
Episode quality, not raw share.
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
    """sign(touch vel) x mean agreement episode length (rows)."""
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
    return part.select((mean_run * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_300s",
    mechanism=(
        "Episode quality of two-layer book coherence: the MEAN length of "
        "touch/deep velocity-agreement episodes inside the trailing "
        "300s -- agree-row count divided by episode-start count, signed "
        "by the touch velocity. The admitted oir_fbi_zvel_agree_dur "
        "counts the raw share of rows where the oir z-velocity and the "
        "full-book z-velocity point the same way; a 60% share made of "
        "many two-row flickers is chop, while a 60% share made of "
        "episodes averaging 40 rows each is a persistent commitment of "
        "the whole book to one direction. Mean run length separates "
        "these regimes -- a new duration substrate (runs-per-window "
        "normalization) on an admitted gate. Predicted positive RankIC "
        "at 15-900s like the parent; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R13D brief direction (b): new duration substrate -- "
        "consecutive-run-length of gate states (mean run in the rolling "
        "window) on the admitted touch/deep coherence gate."
    ),
    compute=compute,
)
