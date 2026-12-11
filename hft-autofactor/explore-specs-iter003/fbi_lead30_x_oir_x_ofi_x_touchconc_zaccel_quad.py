"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead30_x_oir_x_ofi_x_touchconc_zaccel_quad: kinematic variant on the
deeper lag -- the 30s deep-lead gap confirmed by oir, ofi_15s and the
touch-concentration z-ACCELERATION (curvature) leg.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs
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
    """lead30 * |zo| * |zof| * |za| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)  # touch curvature
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == za.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * za.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_touchconc_zaccel_quad",
    mechanism=(
        "Curvature-confirmed slow propagation: the 30s deep-lead gap "
        "emitted only when the oir regime, z_300(ofi_15s) flow AND the "
        "touch-concentration z-acceleration all share the lead sign, "
        "weighted by all three magnitudes. The combination is the "
        "slowest lead with the fastest kinematic order: a reserve "
        "program already half a minute old whose executable commitment "
        "is COMPOUNDING right now is late in its chain yet still "
        "steepening -- the least exhausted, most urgent form of slow "
        "propagation. If the 15s-lead curvature quad works, this tests "
        "whether the curvature confirmation transfers down the lag "
        "surface to programs with more elapsed runway; predicted "
        "positive RankIC at 15-300s in the lead direction."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12C brief direction 7 extended: curvature leg on the "
        "30s-lag lead, combining direction 3's lead measurement with "
        "direction 7's kinematic order."
    ),
    compute=compute,
)
