"""Explore-lane prototype spec (iter-003 R10, family R10C).

premium_conc_mismatch_dur_x_stretch: regime-concentrated form of the ADMITTED
premium_conc_mismatch_dur -- touch-signed premium-vs-touch mismatch share
emitted ONLY when the premium LEVEL is stretched (|z_300(iopv_premium)|>=1.5).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5      # 5 x 3s rows = 15s velocity lookback
GATE = 1.5   # |z_300(iopv_premium)| stretch threshold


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
    """mismatch share x touch sign x stretch gate; non-stretch rows 0.0."""
    zv = _z(pl.col("iopv_velocity"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    mm = (zv.sign() != vc.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    zp = _z(pl.col("iopv_premium"), W)
    gate = (zp.abs() >= GATE).cast(pl.Float64)
    return part.select((share * vc.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_conc_mismatch_dur_x_stretch",
    mechanism=(
        "Regime-concentrated form of the admitted mismatch factor: the touch-"
        "signed premium-vs-touch mismatch share (identical to the admitted "
        "premium_conc_mismatch_dur) emitted ONLY when the premium LEVEL is "
        "stretched, i.e. |z_300(iopv_premium)| >= 1.5; non-stretched rows are "
        "exactly 0.0. The parent factor says a sustained premium-vs-touch sign "
        "disagreement resolves toward the executable touch; that resolution "
        "pressure is strongest when there is an actual stretched gap to close -- "
        "restoration arbitrage is queued and the mismatch direction decides which "
        "way the gap resolves. Concentrating the share on stretched-gap rows "
        "isolates the high-conviction subset where AP economics actively pull the "
        "premium toward the touch's migration direction, and decorrelates from "
        "the admitted parent (which fires on all rows) by conditioning on premium "
        "level. Value carries the touch sign; predicted positive RankIC. Rows "
        "outside the stretch regime are exactly zero; warm-up null."
    ),
    info_set="iopv_premium, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10C family brief: regime-gated concentration of the admitted "
        "premium_conc_mismatch_dur factor onto stretched-premium rows (|z|>=1.5) "
        "to differentiate from the admitted parent in the library."
    ),
    compute=compute,
)
