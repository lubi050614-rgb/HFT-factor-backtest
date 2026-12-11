"""Explore-lane prototype spec (iter-003 R10, family R10C).

premium_conc_agree_dur: trailing 300s SHARE of rows where the premium
velocity z-sign and the touch-concentration z-velocity sign AGREE, signed by
the touch direction -- agree twin of the admitted mismatch factor.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share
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
    """sign(touch vel) x trailing share of premium-vs-touch sign AGREEMENT."""
    zv = _z(pl.col("iopv_velocity"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    agree = (zv.sign() == vc.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_conc_agree_dur",
    mechanism=(
        "Agree twin of the admitted mismatch factor: the trailing-300s SHARE of "
        "rows where the premium velocity z-sign and the touch-concentration 15s "
        "z-velocity sign AGREE, signed by the touch direction. The admitted "
        "premium_conc_mismatch_dur owns the disagreement rows (one layer is "
        "display, resolves toward touch); this owns the complementary AGREEMENT "
        "rows, where the premium drift and the executable touch migration have "
        "pointed the same way for minutes. That is a backed displacement: the "
        "premium gap is being actively defended/extended by committed queue "
        "migration at the tradeable price, so restoration arbitrage faces stacked "
        "opposition and the drift CONTINUES. Same pair and duration/share form as "
        "the admitted parent, differentiated by the agree-vs-mismatch flip. "
        "Predicted POSITIVE RankIC (continuation) at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10C family brief: agree-vs-mismatch flip of the admitted "
        "premium_conc_mismatch_dur -- sustained premium-vs-touch AGREEMENT share "
        "signed by the executable touch layer as the continuation regime."
    ),
    compute=compute,
)
