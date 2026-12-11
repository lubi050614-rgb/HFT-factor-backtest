"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_accel_x_oir_x_touchconc_triple: triple-confirmation upgrade of the
admitted fbi_lead_accel_x_oir_agree (+0.1035) -- the building-lead
acceleration gated on BOTH the slow oir regime and z_300(touch-conc
asymmetry) sharing the acceleration sign (display-layer confirmation).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback / accel differencing
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """accel * |zo| * |zc| gated on regime AND display sharing accel sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    acc = _z(lead15.diff(VEL), W)              # 15s acceleration of the lead
    agree = (
        (acc.sign() == zo.sign()) & (acc.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select((acc * zo.abs() * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_x_oir_x_touchconc_triple",
    mechanism=(
        "Display-confirmed building lead: the admitted building-lead "
        "cell (15s acceleration of the deep-lead gap, weighted by "
        "|z_300(oir)|, gated on the oir regime sharing the acceleration "
        "sign) gains a touch-layer third leg -- z_300(bid1/depth5_bid - "
        "ask1/depth5_ask) must also share the acceleration's sign. "
        "Unlike the batch's ofi-legged sibling, this confirmation comes "
        "from DISPLAYED commitment rather than executed urgency: an "
        "accelerating reserve edge whose direction the best-price "
        "thickness is simultaneously piling into shows the program is "
        "recruiting the executable layer's visible inventory, the "
        "costliest form of participation to fake. Predicted positive "
        "RankIC at 15-60s, preserving the parent's direction."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11A brief direction 4: touch-concentration third leg "
        "on the admitted fbi_lead_accel_x_oir_agree (+0.1035) -- the "
        "display-layer counterpart of the ofi-legged variant."
    ),
    compute=compute,
)
