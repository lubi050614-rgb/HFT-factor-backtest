"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_premium_vel_agree: second difference of the
touch-concentration z-score, weighted by |z_300(iopv_velocity)| and emitted
only when the premium-velocity z shares the acceleration's sign. Pure
premium-FLOW lens (velocity magnitude, not the level displacement weight of
the R11C premium-agree sibling).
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
    """zaccel * |z_prem_vel| gated on prem-vel sharing accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zv_p = _z(pl.col("iopv_velocity"), W)
    agree = (za.sign() == zv_p.sign()).cast(pl.Float64)
    return part.select((za * zv_p.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_premium_vel_agree",
    mechanism=(
        "Premium-flow-confirmed accelerating queue-piling: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by |z_300(iopv_velocity)| and "
        "emitted ONLY when the premium-velocity z shares the "
        "acceleration's sign; gate-failure rows are exactly zero. The "
        "R11C premium-agree sibling weights by the premium LEVEL "
        "displacement, asking whether a wide gap coexists with the "
        "pulse; this pure-velocity lens instead scales with how FAST "
        "the gap is moving right now. An executable curvature that is "
        "compounding while the nav gap is itself opening unusually fast "
        "in the same direction is fresh arbitrage pressure arriving "
        "under the pulse -- AP restoration flow must cross a wall that "
        "is thickening while the dislocation ACCELERATES, so the pulse "
        "continues. Predicted positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_velocity",
    inspiration=(
        "iter-003 R13B direction (a): premium gates on the touch "
        "acceleration axis -- the premium_vel agree construction "
        "mirroring the admitted wdi-agree lens, velocity-magnitude "
        "weight instead of the R11C level-displacement weight."
    ),
    compute=compute,
)
