"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_ts_agree_x_touchconc: triple confirmation across the lag surface
AND the touch layer -- multi-lag agreement lead emitted weighted by
|z_300(touch-conc)| only when both lags and the touch layer all share sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD60 = 20  # 20 x 3s rows = 60s lag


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
    """ts_agree * |zc| gated on touch-conc sharing the lead sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)
    vf_lag60 = (zf - zf.shift(VEL)).shift(LEAD60)
    lead15 = _z(vf_lag15 - vo, W)
    lead60 = _z(vf_lag60 - vo, W)
    lag_agree = (lead15.sign() == lead60.sign()).cast(pl.Float64)
    touch_agree = (lead15.sign() == zc.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * lead60.abs() * lag_agree * zc.abs() * touch_agree)
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree_x_touchconc",
    mechanism=(
        "Triple confirmation spanning the lag surface and the touch "
        "layer: the multi-lag agreement lead (both the 15s and 60s lags "
        "pointing the same way) further gated by touch-concentration "
        "agreement, weighted by |z_300(touch-conc asymmetry)|. This "
        "upgrades the admitted fbi_lead_ts_agree (-0.1517) by demanding "
        "that the executable layer ratify the lag-surface signal: queue "
        "concentration at the best price is the layer where intent "
        "becomes tradeable, and it is constructionally independent of "
        "the imbalance velocities that form the lead. When the deep "
        "book led persistently across BOTH lags AND the touch is "
        "presently concentrated on the same side, reserve positioning "
        "has survived from deep history to the executable tip -- the "
        "most confirmed continuation cell, predicted positive at "
        "15-300s and 900s. Any leg failing (lag disagreement or "
        "touch-neutral/opposite rows) yields exactly zero."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R10B family brief: multi-lag agreement further gated "
        "by touch-conc agreement (triple: both lags + touch layer same "
        "sign), weighted by the touch z."
    ),
    compute=compute,
)
