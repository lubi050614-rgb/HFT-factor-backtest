"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_strength:
conviction-scaled form of the curvature-confirmed quad -- the four-layer
agreement further weighted by the mean magnitude of its three confirming
legs (total agreement mass).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs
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
    """zaccel quad scaled by mean(|zo|, |zof|, |za|) agreement mass."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)  # touch curvature
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == za.sign())
    ).cast(pl.Float64)
    quad = lead15 * zo.abs() * zof.abs() * za.abs() * agree
    strength = (zo.abs() + zof.abs() + za.abs()) / 3.0
    return part.select((quad * strength).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_strength",
    mechanism=(
        "Total-agreement-mass conviction on the curvature quad: the "
        "admitted zaccel-confirmed quad (15s deep-lead gap ratified by "
        "the oir regime, the ofi_15s flow and the touch-curvature leg, "
        "weighted by their magnitudes) multiplied once more by the MEAN "
        "of the three confirming-leg magnitudes. Single-axis weights "
        "(w_oir_abs style) re-emphasize one layer; the mean magnitude "
        "instead rewards episodes where ALL confirming layers are jointly "
        "strong -- a broadly-corroborated curvature episode rather than "
        "one extreme axis carrying a weak remainder. Episodes confirmed "
        "across the board are the costliest to oppose and should "
        "dominate the continuation resolution at reduced weight elsewhere. "
        "Predicted positive RankIC at 15-60s in the lead direction; "
        "watchlist proximity to the parent quad is the expected failure "
        "mode per the R12 weighted-vs-parent pattern."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (b): conviction-weighting beyond "
        "w_oir_abs -- agreement-strength weight, one weight per base "
        "(here the admitted zaccel quad, R12 t 21.0); champion-quad "
        "re-weighting avoided per the known rho 0.9999 clone death."
    ),
    compute=compute,
)
