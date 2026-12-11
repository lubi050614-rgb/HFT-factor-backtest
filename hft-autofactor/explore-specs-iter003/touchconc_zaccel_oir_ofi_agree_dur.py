"""Explore-lane prototype spec (iter-003 R12, family R12B).

touchconc_zaccel_oir_ofi_agree_dur: trailing 300s SHARE of rows where the
touch-concentration z-acceleration sign agrees with BOTH the oir z-sign and
the ofi_15s z-sign, signed by the acceleration direction -- the duration
analog of the admitted zaccel triple.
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
    """sign(touch zaccel) x share of rows all three layer signs agree."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((za.sign() == zo.sign()) & (za.sign() == zf.sign())).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * za.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zaccel_oir_ofi_agree_dur",
    mechanism=(
        "Sustained compounding alignment: the trailing-300s share of rows "
        "where the touch-concentration z-acceleration sign agrees with "
        "BOTH the oir z-sign and the ofi_15s z-sign, signed by the "
        "acceleration direction; warm-up null, never zero-filled. The "
        "admitted touch_conc_zaccel_x_oir_x_ofi_triple gates single "
        "pulses on exactly these three layers; this is its regime-"
        "DURATION analog -- minutes during which executable curvature "
        "keeps compounding while quoting intent and aggressor flow both "
        "lean the same way. A one-row agreement is a pulse, a multi-"
        "minute one is a structural urgency regime: stacked interest on "
        "every layer keeps pushing in the signed direction. Predicted "
        "positive RankIC at 15-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R12B direction 4: duration analog of the admitted "
        "zaccel triple's gate -- sustained three-layer acceleration "
        "agreement signed by the touch layer."
    ),
    compute=compute,
)
