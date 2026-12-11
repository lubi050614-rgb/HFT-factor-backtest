"""Explore-lane prototype spec (iter-003 round 15, family R15C).

oir_fbi_zvel_agree_spell_w_oir_abs: WEIGHTED-DUR form scan -- live spell
age of the CURRENT unbroken touch/deep velocity-agreement episode, signed
by the touch velocity and weighted by |z_300(oir)|. First-passage duration
instead of a trailing mean run; zero outside an active episode.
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
    """sign(touch vel) x |z_300(oir)| x current agree spell length (rows)."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * vo.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_spell_w_oir_abs",
    mechanism=(
        "Live spell age of two-layer coherence under belief weighting: the "
        "number of consecutive 3s rows the touch (oir) and deep (full-"
        "book) z-velocities have pointed the same way WITHOUT "
        "INTERRUPTION right now, signed by the touch velocity and weighted "
        "by |z_300(oir)|; zero outside an active agreement episode; "
        "warm-up null. The champion carrier averages episode lengths over "
        "the trailing 300s, mixing fresh spells with stale ones; the "
        "current spell length is the first-passage duration SINCE the "
        "coherence began -- each additional unbroken row is another quote "
        "refresh at which BOTH layers kept moving together under a tilted "
        "regime, the freshest conviction clock in the lineage. Newly "
        "broken episodes reset to zero exactly when the structure breaks. "
        "Predicted positive RankIC at 15-900s; rho against the champion "
        "meanrun carrier is the main death channel."
    ),
    info_set="ts_ms, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15C brief direction (b): weighted-dur form scan -- "
        "spell form (weighted unbroken-agreement episode age) on the "
        "admitted w_oir_abs weighting."
    ),
    compute=compute,
)
