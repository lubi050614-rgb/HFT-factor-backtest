"""Explore-lane prototype spec (iter-003 R10, family R10A).

touch_conc_zvel_x_premium_agree: premium-regime-confirmed touch
concentration -- the 15s z-velocity of the touch-concentration asymmetry,
weighted by |z_300(iopv_premium)|, emitted only when z_300(iopv_velocity)
shares the pulse's sign. Two admitted sources, untried joint.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """zvel * |z_premium| gated on premium-velocity sign agree; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_premium"), W)
    zvel_p = _z(pl.col("iopv_velocity"), W)
    agree = (zv.sign() == zvel_p.sign()).cast(pl.Float64)
    return part.select((zv * zp.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_premium_agree",
    mechanism=(
        "Premium-regime-confirmed queue-piling: the 15s z-velocity of the "
        "touch-concentration asymmetry (bid1/depth5_bid - "
        "ask1/depth5_ask), weighted by |z_300(iopv_premium)| and emitted "
        "ONLY when z_300(iopv_velocity) shares the pulse's sign. Both "
        "sources are already admitted -- touch_conc_asym_zvel_15s (the R8 "
        "touch-layer champion) and the premium velocity/level regime family "
        "(R8/R9 champions) -- but their joint has never been submitted. "
        "Queue actively piling at the executable touch while the premium is "
        "BOTH displaced and still moving the same way is tradeable-level "
        "commitment backed by nav dislocation: AP restoration must cross "
        "that wall while the gap widens, so the pulse continues. Rows with "
        "opposing premium velocity are exactly zero; the value carries the "
        "pulse sign, predicted positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium, iopv_velocity",
    inspiration=(
        "iter-003 R10A family brief direction 11: joint of the admitted "
        "touch-concentration z-velocity with the admitted premium regime -- "
        "gate on premium velocity, weight by premium displacement z."
    ),
    compute=compute,
)
