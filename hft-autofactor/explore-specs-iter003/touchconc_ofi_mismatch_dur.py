"""Explore-lane prototype spec (iter-003 R10, family R10C).

touchconc_ofi_mismatch_dur: trailing 300s SHARE of rows where the
touch-concentration z-velocity sign and the live order-flow z-sign DISAGREE,
signed by the touch direction -- executable migration vs live order stream.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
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
    """sign(touch vel) x share of touch-vs-ofi sign mismatch; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (vc.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_dur",
    mechanism=(
        "Executable migration against the live order stream: the trailing-300s "
        "SHARE of rows where the touch-concentration 15s z-velocity sign and the "
        "ofi_15s z-sign disagree, signed by the touch direction. Touch "
        "concentration tracks queue-size migration at the tradeable price; "
        "ofi_15s is the live stream of order deltas. When the executable touch is "
        "migrating one way while the incoming order flow pushes the other for "
        "minutes, the displayed touch posture is not being fed by live flow -- it "
        "is display likely to be pulled, and the resolution follows the executable "
        "touch that is costliest to maintain. This ports the admitted "
        "premium_conc_mismatch_dur duration/share recipe onto the touch-vs-"
        "orderflow pair, joining the resting- and flow-conditioned siblings in the "
        "R10C family. Share form: a momentary split is noise, a multi-minute one "
        "is a regime. Predicted positive RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10C family brief: porting the admitted cross-layer sign-"
        "mismatch duration recipe to the touch-concentration vs live-order-flow "
        "(ofi_15s) pair, signed by the executable touch layer."
    ),
    compute=compute,
)
