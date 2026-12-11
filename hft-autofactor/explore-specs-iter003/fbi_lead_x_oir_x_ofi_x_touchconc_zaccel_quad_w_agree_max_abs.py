"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_max_abs: max-functional
belief swap on the champion-lineage curvature quad -- the product of the
gate magnitudes REPLACED by the MAX among the agreeing gate layers
(curvature measured by z-of-acceleration extremeness, a belief magnitude).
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
    """lead15 x max(|zo|, |zof|, |curvature belief|) on agree rows, else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)  # touch curvature
    zza = _z(za, W)  # curvature belief = extremeness of the curvature itself
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == za.sign())         # gate on the raw curvature sign
    ).cast(pl.Float64)
    agree_max = pl.max_horizontal(zo.abs(), zof.abs(), zza.abs())
    return part.select(
        (lead15 * agree_max * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_max_abs",
    mechanism=(
        "Max-functional belief swap on the champion-lineage curvature "
        "quad: the admitted touchconc zaccel quad (15s deep-lead gap "
        "ratified by the oir regime, the ofi_15s flow and the touch-"
        "concentration curvature, product-weighted; the kinematic heir "
        "of the champion quad lineage) with the product weight "
        "REPLACED by the MAX among the agreeing gate layers "
        "{z_300(oir), z_300(ofi_15s), curvature belief}, the curvature "
        "leg entering the max as the extremeness of its own trailing "
        "distribution (z-of-acceleration) -- the same belief-magnitude "
        "convention the five_one carrier uses for touch migration, "
        "keeping the three axes scale-comparable. A curvature-"
        "confirmed reserve lead dominated by a SINGLE stretched "
        "conviction axis -- resting regime, aggressor flow, or "
        "compounding executable commitment -- is urgency-build "
        "concentrated on its dominant dimension, the configuration "
        "most costly to oppose. Predicted positive RankIC at 15-60s in "
        "the lead direction; conflict rows exactly zero; dedup rho "
        "against the product-weighted parent (and its mean-agreement-"
        "mass sibling) is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R16D brief direction (4.4): agree_max_abs ports to "
        "the remaining carriers -- the touchconc_zaccel quad carrier."
    ),
    compute=compute,
)
