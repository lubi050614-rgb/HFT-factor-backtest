"""Explore-lane prototype spec (iter-003 R15, family R15D).

oir_fbi_zvel_agree_xwin_persist_dur: cross-window persistence of two-layer
book coherence -- trailing share of rows where the touch (oir) z-velocity and
the full-book (fbi) z-velocity point the SAME way under BOTH a fast 60s
z-view and the slow 300s z-view, signed by the slow touch direction. The
admitted xwin recipe ported to the flow/coherence carrier.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20   # 20 x 3s rows = 60s trailing window for the fast z-view
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """sign(slow touch vel) x share of rows velocity-agree in BOTH windows."""
    fbi = _fullbook_imb()
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(fbi, W)
    vo, vf = zo - zo.shift(LAG), zf - zf.shift(LAG)
    agree_s = vo.sign() == vf.sign()
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(fbi, W_F)
    vo_f, vf_f = zo_f - zo_f.shift(LAG), zf_f - zf_f.shift(LAG)
    agree_f = vo_f.sign() == vf_f.sign()
    persist = (agree_s & agree_f & (vo.sign() == vo_f.sign())).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent two-layer book coherence: the "
        "trailing-300s share of rows where the touch z-velocity (oir z "
        "diff 5) and the full-book z-velocity (fbi z diff 5) point the "
        "SAME way SIMULTANEOUSLY under a fast 60s z-view and the slow "
        "300s z-view, signed by the slow touch direction. The admitted "
        "oir_fbi_zvel_agree_dur measures single-window coherence; this "
        "cell ports the quad_consensus / five_one cross-window recipe "
        "(+0.1803 t 21.7, +0.1383 t 31.4) onto the flow carrier. When the "
        "tradeable tip and the deep queue migrate together on EVERY time "
        "scale -- the fast and the slow views both see the same committed "
        "direction -- the whole book is locked in one way at once; a "
        "coherence that flips between scales is churn. Persistent "
        "coherence should continue in the touch direction: POSITIVE "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15D brief direction (a): xwin persist ports -- the "
        "admitted cross-window persistence recipe on the oir_fbi_zvel_"
        "agree base (coherence holding across a 60s and a 300s z-view)."
    ),
    compute=compute,
)
