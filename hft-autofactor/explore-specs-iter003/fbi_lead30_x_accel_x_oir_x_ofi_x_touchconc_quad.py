"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead30_x_accel_x_oir_x_ofi_x_touchconc_quad: alternative composition --
a CROSS-TIMESCALE base: the 30s-lag lead emitted only when the 15s
acceleration of the lead shares its sign, then gated on oir, ofi_15s and
touchconc as the quad legs, weighted by all three magnitudes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback / accel differencing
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
    """lead30 gated on accel sign, then x |zo|*|zof|*|zc| x triple agree."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                     # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    lead15 = _z((zf - zf.shift(VEL)).shift(VEL) - vo, W)
    acc = _z(lead15.diff(VEL), W)               # 15s acceleration of lead
    acc_agree = (acc.sign() == lead30.sign()).cast(pl.Float64)
    base = lead30 * acc_agree                   # cross-timescale base
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select(
        (base * zo.abs() * zof.abs() * zc.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_accel_x_oir_x_ofi_x_touchconc_quad",
    mechanism=(
        "Cross-timescale verification quad: the base is the 30s-lag "
        "deep-lead gap emitted ONLY when the 15s acceleration of the "
        "lead shares its sign (oldest lead verified by the newest "
        "derivative), then gated on the oir regime, the z_300(ofi_15s) "
        "flow and the touch-concentration display all sharing the lead "
        "sign, weighted by all three magnitudes. A reserve program half "
        "a minute old whose fastest kinematic reading still points the "
        "same way is NOT exhausted -- its newest increments keep "
        "compounding in the program's direction, the combination of slow "
        "persistence and fast urgency that single-lag quads cannot "
        "isolate. Conflict between lag and acceleration zeroes the row. "
        "Predicted positive RankIC at 15-900s in the lead direction; the "
        "slow base carries toward the longer horizons like the admitted "
        "lead30 lineage."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (c): lead30 x accel cross base "
        "with the touchconc quad legs; both parent bases (lead30 quad "
        "w_oir_abs, accel quad) admitted in R12."
    ),
    compute=compute,
)
