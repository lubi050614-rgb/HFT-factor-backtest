"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zaccel_x_fbi_veldiff_agree: touch-concentration z-acceleration
weighted by |z_300(contemporaneous deep-vs-touch velocity divergence)| and
emitted only when the divergence shares the acceleration's sign. Cross-layer
kinematic confirmation via velocity divergence (NOT the dead lagged lead
gap).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s velocity/acceleration step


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
    """zaccel * |veldiff z| gated on sharing the accel sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)               # touch-regime z-velocity now
    vf = zf - zf.shift(VEL)               # full-book z-velocity now
    div = _z(vf - vo, W)                  # contemporaneous deep-minus-touch velocity divergence
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    agree = (za.sign() == div.sign()).cast(pl.Float64)
    return part.select((za * div.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_fbi_veldiff_agree",
    mechanism=(
        "Deep-flow kinematics confirming touch curvature: the touch-"
        "concentration z-acceleration (carrier) weighted by |z_300 of the "
        "CONTEMPORANEOUS divergence between the full-book imbalance "
        "z-velocity and the oir z-velocity|, emitted ONLY when that "
        "divergence shares the acceleration's sign; gate-failure rows are "
        "exactly zero. Unlike the lagged deep-lead gap (whose agree gates "
        "on touch z-kinematics died repeatedly), this conditions on "
        "relative speed RIGHT NOW: reserves migrating one-sided FASTER "
        "than the top-of-book regime, in the same direction the touch "
        "curvature is compounding, is backing arriving under the pulse "
        "this instant. Acceleration with such contemporaneous deep "
        "support is propagation, not display, so it continues in the "
        "value's sign direction. Predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12B direction 5: cross-layer kinematic confirmation "
        "of touch curvature via contemporaneous fbi-vs-oir velocity "
        "divergence -- explicitly NOT the dead lagged deep-lead gate."
    ),
    compute=compute,
)
