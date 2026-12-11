"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs: conviction-scaled form of
the admitted champion quad -- the four-layer agreement value further
weighted continuously by |z_300(oir)| (the regime magnitude enters squared),
with no discrete cutoff.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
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
    """champion quad further scaled by |z_300(oir)|; regime enters squared."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zc.sign())
    ).cast(pl.Float64)
    quad = lead15 * zo.abs() * zof.abs() * zc.abs() * agree
    return part.select((quad * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs",
    mechanism=(
        "Conviction-scaled maximal confirmation: the admitted champion "
        "quad (deep-lead gap gated on oir, ofi_15s and touch-conc all "
        "sharing the lead sign, weighted by all three magnitudes) "
        "multiplied once more by |z_300(oir)|, so the quoting-regime "
        "magnitude enters squared and no discrete cutoff is applied. The "
        "economic claim is unchanged -- reserves leading with every "
        "front-end layer aligned continues in the lead direction -- but "
        "the rows where the regime itself is strongly tilted should "
        "carry disproportionate resolution conviction: a four-layer "
        "agreement under an extreme regime is the costliest configuration "
        "to oppose, while weak-regime agreements are retained at reduced "
        "weight instead of being excluded. The w_oir_abs recipe beat its "
        "parent by +0.036 IC in round 11; predicted positive RankIC at "
        "15-60s, improving on or dedup-dead against the champion quad."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12C brief direction 4: magnitude-weighting the "
        "admitted fbi_lead_x_oir_x_ofi_x_touchconc_quad by |z_300(oir)|; "
        "the w_oir_abs conviction-scaling recipe beat its parent by "
        "+0.036 IC in round 11."
    ),
    compute=compute,
)
