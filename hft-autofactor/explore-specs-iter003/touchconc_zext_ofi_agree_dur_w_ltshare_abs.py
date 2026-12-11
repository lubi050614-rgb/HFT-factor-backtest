"""Explore-lane prototype spec (iter-003 R17, family R17A).

touchconc_zext_ofi_agree_dur_w_ltshare_abs: the admitted ofi-agree touch-
concentration extremity duration carrier weighted by
|z_300(large_trade_share_60s)| -- the UNSIGNED participation lens, the
incremental sibling of the R16 ltns lens, on a never-lensed carrier.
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
    """sign(touch z) x ofi-confirmed extreme share x |z_300(ltshare)|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select((share * zc.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_w_ltshare_abs",
    mechanism=(
        "Flow-validated extremity under stretched block PARTICIPATION: the "
        "admitted touchconc_zext_ofi_agree_dur (trailing-300s share of "
        "rows with |z_300(touch-concentration asymmetry)| >= 1.5 AND "
        "z_300(ofi_15s) sharing the extremity's sign, signed by the "
        "extremity direction) weighted by |z_300(large_trade_share_60s)| "
        "-- the UNSIGNED share of volume consumed by large prints. R16 "
        "established that ltshare and ltns are same-family but do not eat "
        "each other: the participation-rate coordinate answers a "
        "direction-free question (how much of the tape is block-size) "
        "that the signed net-flow coordinate cannot, and ltshare twice "
        "beat trade_imbalance in R16 head-to-heads. R16B ran this exact "
        "lens on the SISTER persist carrier and died rho 0.8645 against "
        "THIS ofi-agree carrier -- the untested cell is the direct "
        "weighting of the alpha carrier itself. Sustained aggressor-"
        "validated touch extremity while large-print participation is "
        "stretched is institutional feeding of the displayed footprint, "
        "not retail churn. Gate: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward; per horizon IS+OOS NW |t| >= 2.0, "
        "retention >= 0.5 same sign, |mean IC| >= 0.03 IS and OOS; panel "
        "|Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. Predicted "
        "POSITIVE RankIC at 15-900s; rho against the parent carrier and "
        "the ltns-weight sibling is the primary death channel. Warm-up "
        "null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, large_trade_share_60s",
    inspiration=(
        "iter-003 R17A brief direction 2: port the R16 trade-behavior "
        "lenses onto touchconc_zext_ofi_agree_dur; the unsigned "
        "participation (ltshare) magnitude is the incremental sibling of "
        "the ltns lens per the R16 law."
    ),
    compute=compute,
)
