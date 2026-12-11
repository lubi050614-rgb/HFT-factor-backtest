"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead_rangeposvel_quad_xwin_persist_dur: cross-window persistence of the
anchor-confirmed reserve lead -- trailing share of rows where the 15s
deep-lead gap sign is shared by oir, ofi_15s AND the day-range-position
velocity under BOTH a fast 60s z-view and the slow 300s z-view, signed and
weighted by the slow lead. The admitted xwin recipe ported to the
rangeposvel quad-agreement carrier.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20     # 20 x 3s rows = 60s trailing window for the fast z-view
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
LEAD = 5     # 5 x 3s rows = 15s lead/lag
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
    """lead15_s x trailing share of quad-agree rows in BOTH windows."""
    fbi = _fullbook_imb()
    rvel = _range_pos().diff(VEL)
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(fbi, W)
    zof, zrv = _z(pl.col("ofi_15s"), W), _z(rvel, W)
    vo = zo - zo.shift(VEL)
    lead15 = _z((zf - zf.shift(VEL)).shift(LEAD) - vo, W)
    agree_s = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrv.sign())
    )
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(fbi, W_F)
    zof_f, zrv_f = _z(pl.col("ofi_15s"), W_F), _z(rvel, W_F)
    vo_f = zo_f - zo_f.shift(VEL)
    lead15_f = _z((zf_f - zf_f.shift(VEL)).shift(LEAD) - vo_f, W_F)
    agree_f = (
        (lead15_f.sign() == zo_f.sign())
        & (lead15_f.sign() == zof_f.sign())
        & (lead15_f.sign() == zrv_f.sign())
    )
    persist = (agree_s & agree_f & (lead15.sign() == lead15_f.sign())).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_rangeposvel_quad_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent anchor-confirmed reserve lead: the "
        "trailing-300s share of rows where the 15s deep-lead gap "
        "(full-book z-velocity 15s ago minus touch z-velocity) has its "
        "sign simultaneously shared by the oir regime, the ofi_15s flow "
        "and the z-scored 15s day-range-position velocity, under BOTH a "
        "fast 60s z-view and the slow 300s z-view, signed and weighted "
        "by the slow lead. The admitted quad_consensus / five_one xwin "
        "recipe (+0.1803 t 21.7, +0.1383 t 31.4) ported to the "
        "rangeposvel quad-agreement carrier. A reserve program whose "
        "four-layer coherence is invariant across time scales -- the "
        "same lead direction from a 60s and a 300s perspective -- is "
        "durable propagation commitment, while coherence that flips "
        "between scales is churn. Predicted POSITIVE RankIC in the lead "
        "direction at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (a): xwin persist ports -- the "
        "admitted cross-window persistence recipe on the rangeposvel "
        "quad-agreement base (four-layer agreement across a 60s and a "
        "300s z-view)."
    ),
    compute=compute,
)
