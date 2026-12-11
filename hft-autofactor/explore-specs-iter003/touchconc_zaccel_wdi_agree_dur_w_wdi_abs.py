"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_zaccel_wdi_agree_dur_w_wdi_abs: conviction-scaled duration analog
of the R12B champion pulse touch_conc_zaccel_x_wdi_agree -- trailing share
of rows where the touch-conc z-acceleration sign agrees with the whole-book
wdi z-sign, weighted by the wdi regime extremity.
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
    """sign(touch zaccel) x |z_300(wdi)| x wdi-agreement share."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zw = _z(pl.col("wdi"), W)
    agree = (za.sign() == zw.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * za.sign() * zw.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zaccel_wdi_agree_dur_w_wdi_abs",
    mechanism=(
        "Conviction-scaled sustained whole-book-validated compounding: "
        "the duration analog of the R12B champion pulse "
        "touch_conc_zaccel_x_wdi_agree (15s +0.1873, 3 horizons) -- "
        "trailing-300s share of rows where the touch-concentration "
        "z-acceleration sign agrees with the 5-level depth-weighted "
        "whole-book imbalance z-sign, signed by the acceleration, "
        "multiplied by |z_300(wdi)|. wdi is an independent third book "
        "lens (depth-weighted, all five visible levels) distinct from "
        "the touch-only oir; a single agreed pulse says the whole book "
        "leans with the curvature, but minutes of agreement inside an "
        "EXTREME depth-imbalance regime are a structural urgency the "
        "single pulse cannot express -- the committed version of the "
        "champion cell. Duration stays a plain frequency share (champion "
        "w_oir_abs recipe, row scaling). Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, wdi",
    inspiration=(
        "iter-003 R13D brief direction (a): port conviction-weighting to "
        "bases not yet weighted -- new duration substrate of the R12B "
        "zaccel x wdi champion pulse, weighted by the agreeing "
        "whole-book regime magnitude."
    ),
    compute=compute,
)
