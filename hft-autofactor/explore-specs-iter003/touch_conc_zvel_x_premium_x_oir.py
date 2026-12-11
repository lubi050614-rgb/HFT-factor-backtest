"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zvel_x_premium_x_oir: the admitted premium-confirmed touch
z-velocity gains the slow quoting-regime leg -- zvel weighted by
|z_300(iopv_premium)| x |z_300(oir)|, emitted only when BOTH the premium
velocity and oir share the pulse sign. Touch x premium x oir on the
touch-velocity base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s velocity lookback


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
    """zvel * |z_prem| * |z_oir| gated on prem-vel AND oir agree; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    zp = _z(pl.col("iopv_premium"), W)
    zvel_p = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    agree = ((zv.sign() == zvel_p.sign()) & (zv.sign() == zo.sign())).cast(pl.Float64)
    return part.select((zv * zp.abs() * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_premium_x_oir",
    mechanism=(
        "Three-leg confirmation of executable queue-piling: the 15s "
        "z-velocity of the touch-concentration asymmetry weighted by "
        "|z_300(iopv_premium)| x |z_300(oir)|, emitted ONLY when both the "
        "premium velocity z and the oir z share the pulse's sign. Lineage: "
        "the admitted touch_conc_zvel_x_premium_agree (+0.1259) gains the "
        "slow quoting-regime leg, running the round-9 champion recipe "
        "(premium x touch x oir) on the touch-VELOCITY base instead of the "
        "premium-velocity base, so the carrier is executable migration "
        "rather than nav drift. A touch pulse backed simultaneously by a "
        "displaced premium still moving the same way and a bid-heavy resting "
        "book is commitment stacked across nav, display and tradeable "
        "layers, so the pulse continues. Gate-failure rows are exactly "
        "zero; the value carries the pulse sign, predicted positive RankIC "
        "at 15-300s."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium, "
        "iopv_velocity, oir"
    ),
    inspiration=(
        "iter-003 R11C direction 2: adding the oir third leg to the "
        "admitted touch_conc_zvel_x_premium_agree -- the premium-confirmed "
        "form gains the slow quoting-regime leg."
    ),
    compute=compute,
)
