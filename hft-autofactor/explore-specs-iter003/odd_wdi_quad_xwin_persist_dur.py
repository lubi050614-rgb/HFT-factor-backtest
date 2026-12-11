"""Explore-lane prototype spec (iter-003 R15, family R15D).

odd_wdi_quad_xwin_persist_dur: cross-window persistence of the deep odd-man
configuration -- trailing share of rows where resting oir, live ofi_15s and
executable touch-concentration z-velocity all AGREE while the depth
imbalance wdi ALONE dissents, under BOTH a fast 60s z-view and the slow
300s z-view, signed by the slow odd depth direction. The admitted
quad_consensus / five_one xwin recipe ported to the wdi odd-man carrier.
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


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(slow odd wdi) x share of rows wdi-odd in BOTH windows."""
    ta = _touch_conc_asym()
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    zc = _z(ta, W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd_s = (so == sf) & (so == st) & (sw != so)
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(pl.col("ofi_15s"), W_F)
    zc_f = _z(ta, W_F)
    vc_f = zc_f - zc_f.shift(LAG)
    zw_f = _z(pl.col("wdi"), W_F)
    so_f, sf_f, st_f, sw_f = zo_f.sign(), zf_f.sign(), vc_f.sign(), zw_f.sign()
    odd_f = (so_f == sf_f) & (so_f == st_f) & (sw_f != so_f)
    # regime persists only if the configuration AND its dissent direction
    # are identical across the two windows
    persist = (odd_s & odd_f & (sw == sw_f)).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sw).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent deep odd-man: the trailing-300s share of "
        "rows where the resting oir z-sign, the live ofi_15s z-sign and "
        "the executable touch-concentration z-velocity sign all AGREE "
        "while the 5-level depth-imbalance wdi z-sign ALONE dissents, "
        "SIMULTANEOUSLY under a fast 60s z-view and the slow 300s z-view, "
        "signed by the slow odd depth direction. Ports the admitted "
        "quad_consensus / five_one cross-window persistence recipe "
        "(+0.1803 t 21.7 and +0.1383 t 31.4 -- xwin persistence lives "
        "only at the aggregate layer) onto the wdi odd-man carrier whose "
        "belief-weighted single-window parent was round 14's highest-IC "
        "factor (+0.2064). Lone deep dissent that survives BOTH time "
        "scales is iceberg-like informed placement re-posted through "
        "hundreds of refreshes, not a transient stale wall; the odd-cell "
        "regularity is that committed lone dissent continues in ITS OWN "
        "direction. Predicted POSITIVE RankIC signed by the odd depth "
        "layer at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15D brief direction (a): xwin persist ports -- the "
        "admitted cross-window persistence recipe on the odd_wdi_quad "
        "base (persistence of the odd-man regime across a 60s and a 300s "
        "z-view, not a pulse)."
    ),
    compute=compute,
)
