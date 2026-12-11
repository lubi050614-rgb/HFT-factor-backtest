"""Explore-lane prototype spec (iter-003 R11, family R11C).

touchconc_ofi_mismatch_dur_x_range_stretch: the admitted touch-signed
executable-vs-flow mismatch duration concentrated into day-range-edge rows
(mid in the bottom or top 15% of the causal intraday range) -- which way
the executable touch points at the range edge decides the breakout or fade.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100        # 100 x 3s rows = 300s trailing window for z AND mismatch share
VEL = 5        # 5 x 3s rows = 15s velocity lookback
EDGE = 0.15    # day-range position stretch threshold (both tails)
EPS = 1e-12    # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = pl.col("high_px")
    lo = pl.col("low_px")
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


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
    """touch-signed mismatch share x day-range-edge gate; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zv.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    pos = _range_pos()
    gate = ((pos <= EDGE) | (pos >= 1.0 - EDGE)).cast(pl.Float64)
    return part.select((share * zv.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_dur_x_range_stretch",
    mechanism=(
        "Executable migration against the live order stream at the day's "
        "range edge: the trailing-300s share of rows where the "
        "touch-concentration 15s z-velocity sign and the ofi_15s z-sign "
        "disagree (the admitted touchconc_ofi_mismatch_dur), signed by the "
        "touch direction and emitted ONLY when mid sits in the bottom or "
        "top 15% of the causal intraday high-low range; mid-range rows are "
        "exactly zero. At a range edge the market is testing breakout or "
        "reversal, and a touch that keeps migrating against unfed live "
        "flow is display that must resolve -- the costliest-to-maintain "
        "executable layer decides which way the edge resolves. Lineage: "
        "R11C's day-range-stretch regime applied to the admitted "
        "executable-migration duration. Predicted positive RankIC at "
        "15-900s; warm-up null, regime-gated rows exactly zero."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, mid_px, high_px, low_px",
    inspiration=(
        "iter-003 R11C direction 3: concentrating the admitted "
        "touchconc_ofi_mismatch_dur into the day-range-stretch regime "
        "(both tails of the causal intraday range)."
    ),
    compute=compute,
)
