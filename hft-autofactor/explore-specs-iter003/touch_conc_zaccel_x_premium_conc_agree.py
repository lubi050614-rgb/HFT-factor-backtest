"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_premium_conc_agree: second difference of the
touch-concentration z-score, weighted by |z_300(iopv_velocity)| and emitted
only when the premium-concentration pair is internally consistent -- the
premium-velocity z shares BOTH the acceleration's sign and the touch's own
z-velocity sign.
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
    """zaccel * |z_prem_vel| gated on the premium-conc pair agreeing; else 0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    vt = zc - zc.shift(VEL)                 # touch-conc z-velocity
    zv_p = _z(pl.col("iopv_velocity"), W)
    agree = ((za.sign() == zv_p.sign()) & (zv_p.sign() == vt.sign())).cast(pl.Float64)
    return part.select((za * zv_p.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_premium_conc_agree",
    mechanism=(
        "Acceleration inside a coherent premium-concentration regime: the "
        "second difference of the touch-concentration asymmetry z-score "
        "over successive 15s steps, weighted by |z_300(iopv_velocity)| "
        "and emitted ONLY when the premium-velocity z shares both the "
        "acceleration's sign AND the touch's own z-velocity sign; any "
        "conflict zeroes the row. R10C established the premium-vs-touch "
        "agreement share as a backed-displacement regime: premium drift "
        "and executable touch migration pointing the same way for "
        "minutes marks a gap actively defended by committed queue "
        "movement. This asks whether a curvature pulse landing INSIDE "
        "such an internally consistent pair -- premium flow, touch "
        "migration trend, and fresh acceleration all one direction -- "
        "continues: restoration arbitrage faces the gap widening, the "
        "wall migrating, and the wall now steepening, three stacked "
        "oppositions, so the pulse continues in its sign direction. "
        "Predicted positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_velocity",
    inspiration=(
        "iter-003 R13B direction (a): premium gates on the touch "
        "acceleration axis -- the premium_conc agree state (R10C "
        "premium-vs-touch agreement regime) as the gate on zaccel."
    ),
    compute=compute,
)
