"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead30_x_touchconc_x_ofi_triple: triple-confirmation upgrade of the
admitted fbi_lead30_x_touchconc_agree (+0.0813) -- the touch-ratified 30s
lead further gated on z_300(ofi_15s) sharing the lead sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s lead/lag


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
    """lead30 * |zc| * |zof| gated on display AND flow sharing gap sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zc.sign()) & (lead30.sign() == zof.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zc.abs() * zof.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_touchconc_x_ofi_triple",
    mechanism=(
        "Flow-backed touch-ratified slow lead: the admitted "
        "fbi_lead30_x_touchconc_agree cell (30s-lag lead weighted by "
        "|z_300(touch-conc)|, gated on the display sharing the lead "
        "sign) gains an independent fast-flow third leg -- z_300(ofi_15s) "
        "must also share the lead sign. The parent's story is a slow "
        "reserve program that has reached the tradeable tip (displayed "
        "thickness on the lead side); adding executed aggressor urgency "
        "asks whether arrival is ALSO happening, completing the "
        "propagation chain deep -> display -> aggressor. A 30s-old "
        "program confirmed on both independent front-end layers is the "
        "least likely to stall; predicted positive RankIC at 15-300s, "
        "preserving the parent's direction."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5, ofi_15s"
    ),
    inspiration=(
        "iter-003 R11A brief direction 5: ofi_15s third leg on the "
        "admitted fbi_lead30_x_touchconc_agree (+0.0813)."
    ),
    compute=compute,
)
