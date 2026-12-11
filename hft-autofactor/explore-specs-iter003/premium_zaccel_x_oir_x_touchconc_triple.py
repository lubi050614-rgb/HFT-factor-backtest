"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_zaccel_x_oir_x_touchconc_triple: triple-confirmed premium curvature
-- the 15s z-acceleration of z_300(iopv_premium) gated by z_300(oir) AND
z_300(touch-concentration asymmetry) both agreeing. Upgrade of the admitted
premium_zaccel_x_oir_agree.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
LAG = 5   # 5 x 3s rows = 15s lookback for velocity and acceleration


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
    """d2z * |z_oir| * |z_touchconc| gated on all three sharing sign; warm-up null."""
    z = _z(pl.col("iopv_premium"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    agree = ((d2z.sign() == zo.sign()) & (d2z.sign() == zc.sign())).cast(pl.Float64)
    return part.select((d2z * zo.abs() * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_zaccel_x_oir_x_touchconc_triple",
    mechanism=(
        "Touch-confirmed premium curvature: the 15s z-acceleration of "
        "z_300(iopv_premium), emitted ONLY when z_300(oir) AND "
        "z_300(touch-concentration asymmetry) both agree with the curvature "
        "sign, weighted by both conviction layers. Round 9 admitted the "
        "parent premium_zaccel_x_oir_agree (+0.1433 at 15s); this adds the "
        "touch-concentration leg from the round-9 triple-gate champion. "
        "Premium curvature WITH a leaning book AND active queue piling at "
        "the executable level cannot be AP creation/redemption closure "
        "(which pushes the premium AGAINST the prevailing book) -- it is "
        "demand actively repricing the ETF against a slow anchor while the "
        "restoration leg is still being assembled, so the displacement "
        "CONTINUES. Conflict rows are exactly zero; the value carries the "
        "acceleration sign, predicted positive RankIC at 15-60s."
    ),
    info_set="iopv_premium, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10A family brief direction 7: champion-recipe upgrade of "
        "the admitted premium_zaccel_x_oir_agree with the touch-"
        "concentration third leg."
    ),
    compute=compute,
)
