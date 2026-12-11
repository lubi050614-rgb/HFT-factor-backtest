"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zvel_x_zaccel_div: signed product of the touch-concentration
z-velocity and z-acceleration -- velocity-vs-acceleration divergence
(exhaustion vs reinforcement) in product form, no gate.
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
    """zvel x zaccel signed product; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    return part.select((zv * za).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_zaccel_div",
    mechanism=(
        "Kinematic reinforcement vs exhaustion on the executable layer: "
        "the signed product of the touch-concentration z-velocity and "
        "z-acceleration (both over 15s steps), ungated, warm-up null. "
        "When velocity and acceleration share sign the pulse is "
        "reinforcing -- commitment still compounding in the direction of "
        "travel; when the acceleration flips against a still-rising "
        "velocity the product goes negative, the exhaustion form where "
        "the pulse is spending its last momentum. Velocity increments "
        "covary positively with velocity under any persistent queue "
        "process, and both kinematic orders carry continuation in the "
        "admitted zvel/zaccel lineage, so the product inherits positive "
        "alignment with the direction of travel while exhaustion cells "
        "pull it negative exactly where continuation is failing. "
        "Predicted positive RankIC at 15-60s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12B direction 3: cross-order divergence zvel x zaccel "
        "in signed-product form -- the exhaustion shape of the touch "
        "kinematic chain."
    ),
    compute=compute,
)
