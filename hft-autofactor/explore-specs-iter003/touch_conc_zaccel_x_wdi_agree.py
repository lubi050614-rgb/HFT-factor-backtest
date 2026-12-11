"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zaccel_x_wdi_agree: second difference of the touch-concentration
z-score, weighted by |z_300(wdi)| and emitted only when the 5-level
depth-weighted imbalance shares the acceleration's sign. A third, non-flow
confirmation lens on the acceleration axis.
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
    """zaccel * |z_wdi| gated on wdi sharing the accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zw = _z(pl.col("wdi"), W)
    agree = (za.sign() == zw.sign()).cast(pl.Float64)
    return part.select((za * zw.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_wdi_agree",
    mechanism=(
        "Accelerating queue-piling under depth-weighted confirmation: the "
        "second difference of the touch-concentration asymmetry z-score "
        "over successive 15s steps, weighted by |z_300(wdi)| and emitted "
        "ONLY when the 5-level depth-weighted imbalance shares the "
        "acceleration's sign; gate-failure rows are exactly zero. The "
        "admitted acceleration triple confirms with oir and ofi; wdi is "
        "the third available book lens and reads the top-five queue "
        "MASS rather than just the best price or fresh flow, so it "
        "conditions on whether the whole near-book leans the same way. "
        "Compounding executable piling while five levels of depth lean "
        "with it is broad-based commitment behind the pulse, so its "
        "impact continues in the value's sign direction. Predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, wdi",
    inspiration=(
        "iter-003 R12B direction 1: non-premium single-leg confirmation "
        "of the touch acceleration axis -- the depth-weighted lens (wdi) "
        "completing oir/ofi/wdi."
    ),
    compute=compute,
)
