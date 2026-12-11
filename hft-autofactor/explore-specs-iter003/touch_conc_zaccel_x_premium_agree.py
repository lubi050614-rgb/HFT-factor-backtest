"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zaccel_x_premium_agree: second difference of the
touch-concentration z-score weighted by |z_300(iopv_premium)| and emitted
only when z_300(iopv_velocity) shares the acceleration's sign. Acceleration
axis on the premium-regime-confirmed branch of the cluster.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs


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


def compute(part: pl.DataFrame) -> pl.Series:
    """zaccel * |z_premium| gated on premium-velocity agree; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zp = _z(pl.col("iopv_premium"), W)
    zvel_p = _z(pl.col("iopv_velocity"), W)
    agree = (za.sign() == zvel_p.sign()).cast(pl.Float64)
    return part.select((za * zp.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_premium_agree",
    mechanism=(
        "Premium-regime-confirmed accelerating queue-piling: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by |z_300(iopv_premium)| and emitted "
        "ONLY when z_300(iopv_velocity) shares the acceleration's sign. "
        "Lineage: the admitted touch_conc_zvel_x_premium_agree (+0.1259) "
        "carries the velocity pulse under the premium regime; this replaces "
        "the pulse with its acceleration, asking whether a queue-piling "
        "regime that is itself steepening while the premium is displaced AND "
        "still moving the same way marks the most urgent commitment. AP "
        "restoration must cross a wall that is thickening while the gap "
        "widens, so the pulse continues. Gate-failure rows are exactly "
        "zero; the value carries the pulse sign, predicted positive RankIC "
        "at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium, iopv_velocity",
    inspiration=(
        "iter-003 R11C direction 1 crossed with the premium-confirmed "
        "branch: acceleration-order variant of the admitted "
        "touch_conc_zvel_x_premium_agree (R10, +0.1259)."
    ),
    compute=compute,
)
