"""Explore-lane prototype spec (iter-003 R17, family R17A).

touchconc_zext_ofi_agree_dur_w_ltns_abs: the admitted ofi-agree touch-
concentration extremity duration carrier weighted by
|z_300(large_trade_net_share_60s)| -- the R16 champion lens ported to a
carrier that has never carried a trade-behavior lens.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign(touch z) x ofi-confirmed extreme share x |z_300(ltns)|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((share * zc.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_w_ltns_abs",
    mechanism=(
        "Flow-validated extremity under an extreme block-flow footprint: "
        "the admitted touchconc_zext_ofi_agree_dur (trailing-300s share of "
        "rows with |z_300(touch-concentration asymmetry)| >= 1.5 AND "
        "z_300(ofi_15s) sharing the extremity's sign, signed by the "
        "extremity direction) weighted by |z_300(large_trade_net_share_"
        "60s)|, the R16 champion lens (t +34.55 on the xwin-persist "
        "carrier, patricide of the agree_max version at rho 0.9979) on a "
        "carrier that has NEVER carried a trade-behavior lens. R16B "
        "tested this lens class one carrier over -- touchconc_zext_"
        "persist_dur x ltshare died rho 0.8645 vs THIS ofi-agree carrier "
        "-- which both warns (lens weights on near-clone carriers get "
        "absorbed) and targets: the ofi-agree carrier is the alpha of "
        "the touchconc-persist cluster and the direct weighting of it "
        "remains untested. The block-flow MAGNITUDE (direction-free) "
        "marks how hard institutional-size prints lean either way; "
        "sustained aggressor-validated touch extremity while block flow "
        "is stretched is the book footprint being fed by big orders, and "
        "the only path to admission is beating the parent's OOS t -- "
        "replacement at high rho is a win, as the R16 champion showed. "
        "Gate: train 55d / OOS 10d + 1d embargo, purged day-blocked "
        "walk-forward; per horizon IS+OOS NW |t| >= 2.0, retention >= 0.5 "
        "same sign, |mean IC| >= 0.03 IS and OOS; panel |Spearman| <= "
        "0.85; pooled dedup |Spearman| <= 0.85. Predicted POSITIVE RankIC "
        "at 15-900s; rho against touchconc_zext_ofi_agree_dur itself is "
        "the primary death channel. Warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17A brief direction 2: port the R16 trade-behavior "
        "lenses onto touchconc_zext_ofi_agree_dur, the alpha carrier of "
        "the touchconc-persist cluster, which no round has lensed."
    ),
    compute=compute,
)
