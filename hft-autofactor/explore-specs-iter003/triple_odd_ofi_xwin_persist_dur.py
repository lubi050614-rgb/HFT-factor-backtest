"""Explore-lane prototype spec (iter-003 R13, family R13C).

triple_odd_ofi_xwin_persist_dur: cross-window persistence of the live-flow
odd-man state -- trailing share of rows where ofi_15s is the lone dissenter
under BOTH a fast 60s z-view and the slow 300s z-view, signed by the odd flow
direction.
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
    """sign(slow odd ofi) x share of rows ofi-odd in BOTH windows."""
    ta = _touch_conc_asym()
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    zc = _z(ta, W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd_s = (so == st) & (sf != so)
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(pl.col("ofi_15s"), W_F)
    zc_f = _z(ta, W_F)
    vc_f = zc_f - zc_f.shift(LAG)
    so_f, sf_f, st_f = zo_f.sign(), zf_f.sign(), vc_f.sign()
    odd_f = (so_f == st_f) & (sf_f != so_f)
    persist = (odd_s & odd_f).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sf).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_ofi_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent flow dissent: the trailing-300s share of "
        "rows where the live ofi_15s z-sign is the lone dissenter against "
        "agreeing resting-oir and executable-touch signs SIMULTANEOUSLY "
        "under a fast 60s z-view and the slow 300s z-view, signed by the "
        "slow odd-flow direction. The admitted triple_odd_ofi_dur measures "
        "lone live-flow dissent on one window; the single-window reading "
        "left the weakest of the three odd cells, so this cell tests "
        "whether restricting to dissent that persists across BOTH time "
        "scales concentrates the signal. Flow that keeps leaning against "
        "both book layers on every view for minutes is sustained informed "
        "order flow rather than a one-off exhaustion pulse, and the "
        "revealed odd-cell regularity is that committed lone dissent "
        "continues in its own direction: POSITIVE RankIC, expected stronger "
        "and more horizon-stable than the parent. Flipping dissent is "
        "excluded. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (c): cross-window consensus -- persistent "
        "vs flipping dissent; the ofi-odd configuration agreement between a "
        "60s and a 300s z-view."
    ),
    compute=compute,
)
