"""Explore-lane prototype spec (iter-003 R15, family R15D).

touchconc_zaccel_oir_ofi_agree_xwin_persist_dur: cross-window persistence of
the three-layer compounding alignment -- trailing share of rows where the
touch-concentration z-acceleration sign agrees with BOTH the oir z-sign and
the ofi_15s z-sign under BOTH a fast 60s z-view and the slow 300s z-view,
signed by the slow acceleration direction. The admitted xwin recipe ported to
the touchconc_oir_ofi triple carrier.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20   # 20 x 3s rows = 60s trailing window for the fast z-view
VEL = 5    # 5 x 3s rows = 15s acceleration step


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
    """sign(slow zaccel) x share of rows triple-agree in BOTH windows."""
    ta = _touch_conc_asym()
    # slow 300s view
    zc = _z(ta, W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    agree_s = (za.sign() == zo.sign()) & (za.sign() == zf.sign())
    # fast 60s view
    zc_f = _z(ta, W_F)
    za_f = zc_f - 2.0 * zc_f.shift(VEL) + zc_f.shift(2 * VEL)
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(pl.col("ofi_15s"), W_F)
    agree_f = (za_f.sign() == zo_f.sign()) & (za_f.sign() == zf_f.sign())
    persist = (agree_s & agree_f & (za.sign() == za_f.sign())).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * za.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zaccel_oir_ofi_agree_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent compounding alignment: the trailing-300s "
        "share of rows where the touch-concentration z-acceleration sign "
        "agrees with BOTH the oir z-sign and the ofi_15s z-sign "
        "SIMULTANEOUSLY under a fast 60s z-view and the slow 300s z-view, "
        "signed by the slow acceleration direction. The admitted "
        "touchconc_zaccel_oir_ofi_agree_dur counts single-window "
        "agreement; this cell ports the cross-window recipe onto the "
        "triple carrier. Executable curvature that keeps compounding "
        "while quoting intent and aggressor flow lean the same way on "
        "BOTH the fast and the slow scale is a structural urgency regime "
        "-- stacked interest re-posted on every layer and every horizon "
        "-- while alignment that exists on only one scale is a pulse. "
        "Persistent triple alignment should continue in the acceleration "
        "direction: POSITIVE RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R15D brief direction (a): xwin persist ports -- the "
        "admitted cross-window persistence recipe on the touchconc_oir_"
        "ofi triple base (three-layer agreement across a 60s and a 300s "
        "z-view)."
    ),
    compute=compute,
)
