"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_zaccel_ofi_x_fbi_zvel_joint_dur: combined-gate duration --
trailing share of rows where TWO independent agreement gates hold
simultaneously in one direction: the zaccel-ofi curvature/flow agreement
AND the oir/full-book velocity coherence. Signed by the curvature.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND joint share
VEL = 5  # 5 x 3s rows = 15s velocity/acceleration step


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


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


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch zaccel) x joint share of two independent agree gates."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zf = _z(pl.col("ofi_15s"), W)
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)   # touch (oir) z-velocity
    vb = zb - zb.shift(VEL)   # full-book z-velocity
    gate1 = za.sign() == zf.sign()   # curvature agrees with live flow
    gate2 = vo.sign() == vb.sign()   # touch migration agrees with deep book
    chain = zf.sign() == vo.sign()   # both gates point one common way
    joint = (gate1 & gate2 & chain).cast(pl.Float64)
    share = joint.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * za.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zaccel_ofi_x_fbi_zvel_joint_dur",
    mechanism=(
        "Simultaneous independent confirmations: the trailing-300s "
        "share of rows where TWO separate agreement gates hold at once "
        "in one direction -- (i) the touch-concentration z-acceleration "
        "sign agreeing with the ofi_15s z-sign (curvature fed by live "
        "flow), and (ii) the oir z-velocity agreeing with the full-book "
        "z-velocity (touch migrating with the deep queue), chained into "
        "a single common sign -- signed by the curvature. Each parent "
        "gate is admitted separately (touchconc_zaccel_ofi_agree_dur, "
        "oir_fbi_zvel_agree_dur); the JOINT time share is a new "
        "combined-gate substrate measuring minutes when the fast "
        "curvature/flow pair AND the slow/deep migration pair are "
        "coherent at once -- the whole confirmation stack aligned "
        "across timescales, the strongest continuation regime the "
        "duration family can express. Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s, "
        "total_bid_vol, total_ask_vol"
    ),
    inspiration=(
        "iter-003 R13D brief direction (b): new duration substrate -- "
        "time share of two independent gates holding simultaneously "
        "(curvature/flow agreement intersected with touch/deep "
        "velocity coherence)."
    ),
    compute=compute,
)
