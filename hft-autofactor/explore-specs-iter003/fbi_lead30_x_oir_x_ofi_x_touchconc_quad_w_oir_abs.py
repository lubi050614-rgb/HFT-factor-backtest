"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs: conviction-scaled form of
the 30s-lag quad -- the four-layer agreement on the deeper-lag lead further
weighted continuously by |z_300(oir)| (regime magnitude enters squared).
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
    """30s quad further scaled by |z_300(oir)|; regime enters squared."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zc.sign())
        & (lead30.sign() == zof.sign())
    ).cast(pl.Float64)
    quad = lead30 * zo.abs() * zc.abs() * zof.abs() * agree
    return part.select((quad * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs",
    mechanism=(
        "Conviction-scaled slow propagation: the 30s-lag quad (30s "
        "deep-lead gap gated on oir, touch-conc and ofi_15s all sharing "
        "the gap sign, weighted by all three magnitudes) multiplied once "
        "more by |z_300(oir)|, so the regime magnitude enters squared "
        "with no discrete cutoff. A half-minute-old reserve program still "
        "ratified on every front-end layer is structural interest; when "
        "that agreement happens under a strongly tilted quoting regime, "
        "the commitment is costliest to unwind and the continuation "
        "conviction should scale with the tilt, while moderate-regime "
        "agreements stay in the signal at reduced weight. The slow-lag "
        "lead pairs naturally with the slow regime axis: both integrate "
        "over minutes. Predicted positive RankIC at 15-300s in the lead "
        "direction."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5, ofi_15s"
    ),
    inspiration=(
        "iter-003 R12C brief direction 4 extended: magnitude-weighting "
        "the fbi_lead30 quad (direction 3) by |z_300(oir)|; the "
        "w_oir_abs recipe beat its parent by +0.036 IC in round 11."
    ),
    compute=compute,
)
