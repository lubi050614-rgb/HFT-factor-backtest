"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_conc_mismatch_dur: trailing 300s SHARE of rows where premium velocity
sign and touch-concentration velocity sign DISAGREE, signed by the touch
direction -- persistent mismatch regime: one of the two is display, trust
the executable layer.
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
    """sign(touch vel) x trailing share of sign-mismatch rows; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    mm = (zv.sign() != vc.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_conc_mismatch_dur",
    mechanism=(
        "Persistent layer disagreement regime: the trailing-300s SHARE of "
        "rows where the premium velocity sign and the touch-concentration "
        "15s z-velocity sign disagree, signed by the touch direction. "
        "Sustained sign disagreement means one of the two layers has been "
        "display rather than intent for minutes: either the premium drift "
        "is a stale-anchor/thin-quote artifact with no executable "
        "commitment behind it, or the touch migration is transient "
        "posturing. The executable layer is the costliest to maintain "
        "(queue-jumping at the tradeable price) and was the stronger "
        "standalone source in round 8, so the mismatch resolves in the "
        "touch's direction: the factor points the way the executable "
        "queue is migrating, weighted by how persistently the premium has "
        "been contradicting it. The share (duration) formulation is the "
        "distinction -- an instantaneous disagreement is noise, a "
        "multi-minute disagreement is a regime. Predicted positive RankIC "
        "at 15-900s; warm-up rows null, never zero-filled."
    ),
    info_set="iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 14: duration/share of cross-layer sign "
        "mismatch between the premium flow and the touch-concentration "
        "migration (regime-share form; one of the two is display)."
    ),
    compute=compute,
)
