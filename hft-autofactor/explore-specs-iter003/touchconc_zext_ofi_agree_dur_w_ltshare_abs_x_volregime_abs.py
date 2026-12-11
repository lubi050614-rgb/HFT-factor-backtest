"""Explore-lane prototype spec (iter-003 round 18, family R18A).

touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_volregime_abs: DOUBLE weighting
on the R17A star carrier -- compose the patricidal ltshare weight (+0.1784,
R17 IC-highest) with the king volregime axis |z_300(rv_300s)|; the two
magnitude lenses are direction-free and construction-distant from each other.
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
    """sign(touch z) x extreme share x |z_300(ltshare)| x |z_300(rv)|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zv = _z(pl.col("rv_300s"), W)
    return part.select(
        (share * zc.sign() * zl.abs() * zv.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_volregime_abs",
    mechanism=(
        "Double magnitude weighting on the R17A star carrier: the "
        "admitted touchconc_zext_ofi_agree_dur (trailing-300s share "
        "of rows with |z_300(touch-concentration asymmetry)| >= 1.5 "
        "AND z_300(ofi_15s) sharing the extremity's sign, signed by "
        "the extremity) weighted by BOTH |z_300(large_trade_share_"
        "60s)| (the patricidal R17 weight, +0.1784@15s IC-highest, "
        "rho 0.9191) and |z_300(rv_300s)| (the R17 king axis). The "
        "two lenses are direction-free magnitudes answering different "
        "questions: block-print participation share (how much of the "
        "tape is institutional-size) versus volatility-regime stretch "
        "(how far the realized-variance state sits from its norm); "
        "they are construction-distant from each other and from the "
        "book/flow carrier. Aggressor-validated touch extremity "
        "persisting while large-print participation AND the "
        "volatility regime are BOTH stretched is the displayed "
        "footprint built in the institutional arena under turbulence "
        "-- triple-confirmed commitment; either lens near-neutral "
        "down-weights the row. Gate (runner-baked): split = \"train "
        "55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward\"; criteria = \"RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85.\" Predicted POSITIVE RankIC "
        "at 15-900s; double-product sparsity under the IC floor and "
        "dedup rho against the ltshare parent and the single volregime "
        "sibling are the death channels. Warm-up null, never zero-"
        "filled."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, "
        "large_trade_share_60s, rv_300s"
    ),
    inspiration=(
        "iter-003 R18A brief direction 4: volregime x ltshare double "
        "weighting on the touchconc ofi-agree carrier -- compose the "
        "two live magnitude lenses."
    ),
    compute=compute,
)
