"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_zaccel_ofi_agree_dur_w_ofi15_abs: conviction-scaled form of the
admitted touchconc_zaccel_ofi_agree_dur -- the sustained two-layer
compounding-alignment duration weighted continuously by |z_300(ofi_15s)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share
VEL = 5  # 5 x 3s rows = 15s acceleration step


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
    """sign(touch zaccel) x |z_300(ofi_15s)| x two-layer agree share."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (za.sign() == zf.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * za.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zaccel_ofi_agree_dur_w_ofi15_abs",
    mechanism=(
        "Conviction-scaled sustained flow-validated compounding: the "
        "admitted touchconc_zaccel_ofi_agree_dur (live on 3 horizons, "
        "panel rho only 0.119) -- trailing-300s share of rows where the "
        "touch-concentration z-acceleration sign agrees with the "
        "ofi_15s z-sign, signed by the acceleration -- multiplied by "
        "|z_300(ofi_15s)|. The parent counts every flow-validated "
        "compounding row equally; the weighting asks whether minutes of "
        "compounding inside an EXTREME aggressor-flow regime are the "
        "committed version: when fresh order flow keeps arriving hard "
        "and one-directionally while the executable touch keeps curving "
        "with it, each successive pulse lands on an already-bending "
        "quote, so continuation conviction scales with the flow-regime "
        "extremity. Duration stays a plain frequency share (champion "
        "w_oir_abs recipe, row scaling). Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R13D brief direction (a): port conviction-weighting to "
        "bases not yet weighted -- the admitted two-layer zaccel-ofi "
        "agreement duration weighted by the agreeing aggressor-flow "
        "magnitude."
    ),
    compute=compute,
)
