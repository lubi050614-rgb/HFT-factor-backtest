"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead30_rangeposvel30_quad_xwin_persist_dur: cross-window persistence of
the DOUBLE-SLOW quad agreement -- trailing share of rows where the 30s-lag
deep-lead gap sign is shared by oir, ofi_15s and the 30s day-range-position
velocity under BOTH a fast 60s z-view and the slow 300s z-view, signed and
weighted by the slow lead.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20     # 20 x 3s rows = 60s trailing window for the fast z-view
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
VEL30 = 10   # 10 x 3s rows = 30s range-position diff window
LEAD = 10    # 10 x 3s rows = 30s lead/lag
EPS = 1e-12  # below this day-range the position is undefined (flat day)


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


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """lead30_s x trailing share of slow-quad-agree rows in BOTH windows."""
    fbi = _fullbook_imb()
    rvel30 = _range_pos().diff(VEL30)
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(fbi, W)
    zof, zrv = _z(pl.col("ofi_15s"), W), _z(rvel30, W)
    vo = zo - zo.shift(VEL)
    lead30 = _z((zf - zf.shift(VEL)).shift(LEAD) - vo, W)
    agree_s = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zrv.sign())
    )
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(fbi, W_F)
    zof_f, zrv_f = _z(pl.col("ofi_15s"), W_F), _z(rvel30, W_F)
    vo_f = zo_f - zo_f.shift(VEL)
    lead30_f = _z((zf_f - zf_f.shift(VEL)).shift(LEAD) - vo_f, W_F)
    agree_f = (
        (lead30_f.sign() == zo_f.sign())
        & (lead30_f.sign() == zof_f.sign())
        & (lead30_f.sign() == zrv_f.sign())
    )
    persist = (agree_s & agree_f & (lead30.sign() == lead30_f.sign())).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead30.sign() * lead30.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_rangeposvel30_quad_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent double-slow propagation: the "
        "trailing-300s share of rows where the admitted double-slow "
        "quad (30s-lag deep-lead gap, oir, ofi_15s and the 30s "
        "day-range-position velocity sharing the lead sign; R14 t 23.1 "
        "at panel rho only 0.27 -- the most orthogonal admitted "
        "rangepos factor) holds SIMULTANEOUSLY under a fast 60s z-view "
        "and the slow 300s z-view, signed and weighted by the slow "
        "lead. The xwin recipe lives only at the aggregate layer "
        "(+0.1803 t 21.7, +0.1383 t 31.4) and has never been ported to "
        "the fbi_lead carriers. A structural, half-minute-integrated "
        "propagation whose four-layer coherence is INVARIANT across "
        "time scales is placement-scale commitment being re-posted "
        "through every refresh cycle; coherence that exists on only one "
        "scale is a stale-book artifact. Predicted POSITIVE RankIC in "
        "the lead direction at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief free slot / direction (a)+(e): the "
        "strongest variant seen -- xwin persistence ported to the "
        "admitted double-slow quad, the most orthogonal rangepos "
        "carrier in the library."
    ),
    compute=compute,
)
