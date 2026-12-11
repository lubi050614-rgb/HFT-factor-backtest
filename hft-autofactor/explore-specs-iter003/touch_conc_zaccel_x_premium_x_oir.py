"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zaccel_x_premium_x_oir: the second difference of the
touch-concentration z-score weighted by |z_300(iopv_premium)| x
|z_300(oir)|, emitted only when BOTH the premium velocity and oir share the
acceleration's sign. Acceleration axis under the full premium+oir
confirmation.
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
    """zaccel * |z_prem| * |z_oir| gated on prem-vel AND oir agree; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zp = _z(pl.col("iopv_premium"), W)
    zvel_p = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    agree = ((za.sign() == zvel_p.sign()) & (za.sign() == zo.sign())).cast(pl.Float64)
    return part.select((za * zp.abs() * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_premium_x_oir",
    mechanism=(
        "Fully confirmed accelerating queue-piling: the second difference "
        "of the touch-concentration asymmetry z-score over successive 15s "
        "steps, weighted by |z_300(iopv_premium)| x |z_300(oir)| and "
        "emitted ONLY when both the premium velocity z and the oir z share "
        "the acceleration's sign. Lineage: crosses R11C's acceleration axis "
        "with the three-leg premium/touch/oir recipe that produced the R9 "
        "champion -- here the carrier is the second derivative of "
        "executable concentration, so the factor isolates pulses that are "
        "compounding while the premium is displaced-and-moving AND the "
        "resting book leans the same way. That is urgency building on the "
        "nav, display and executable layers at once, so it continues. "
        "Gate-failure rows are exactly zero; the value carries the pulse "
        "sign, predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium, "
        "iopv_velocity, oir"
    ),
    inspiration=(
        "iter-003 R11C directions 1 and 2 crossed: acceleration-order "
        "touch-concentration pulse under the full premium-displacement + "
        "oir confirmation."
    ),
    compute=compute,
)
