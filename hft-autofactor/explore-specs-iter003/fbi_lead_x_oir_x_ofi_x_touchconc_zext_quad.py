"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_x_oir_x_ofi_x_touchconc_zext_quad: depth-EXTREMITY fourth leg --
the champion-triple base with the touch-concentration display leg kept but
restricted to its stretched regime (|z_300| >= 1.5): four-layer agreement
only when the executable layer itself is extreme.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 5    # 5 x 3s rows = 15s lead/lag
EXT = 1.5   # |z_300(touch-conc asymmetry)| extremity threshold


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
    """lead15 * |zo| * |zof| * |zc| * 1[|zc|>=1.5] gated on shared sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    ext = (zc.abs() >= EXT).cast(pl.Float64)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zc.abs() * ext * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_touchconc_zext_quad",
    mechanism=(
        "Display-extremity quad: the admitted champion quad with its "
        "touch-concentration leg restricted to the stretched regime -- "
        "the four-layer agreement is emitted only when |z_300(touch-conc "
        "asymmetry)| >= 1.5, else zero, with the concentration magnitude "
        "still weighting the value. The extremity axis is the DISPLAY "
        "leg itself, deliberately NOT the oir regime gate whose "
        "extreme1p5/3sig forms died 2/2 on quad bases: an extreme "
        "one-sided best-price pile that also aligns with reserves "
        "leading, a tilted regime and aggressor flow is committed, "
        "execution-bound thickness (the real-vs-spoof split of the "
        "admitted touch_conc_zext_x_oir_agree), the costliest "
        "configuration to pull. Coverage halves relative to the parent; "
        "the bet is per-row conviction. Predicted positive RankIC at "
        "15-60s, with retention-vs-parent as the main death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): depth-extremity (zext) state "
        "as fourth leg; extremity on the display axis rather than the "
        "regime axis to sidestep the R12 regime-gate retention deaths."
    ),
    compute=compute,
)
