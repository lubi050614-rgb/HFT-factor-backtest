"""Explore-lane prototype spec (iter-003 R11, family R11C).

touchconc_ofi_mismatch_dur_x_prem_stretch: the admitted touch-signed
executable-vs-flow mismatch duration concentrated into stretched-premium
rows (|z_300(iopv_premium)| >= 1.5) -- which way the executable touch
points while the gap is stretched decides the AP resolution.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mismatch share
VEL = 5      # 5 x 3s rows = 15s velocity lookback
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
    """touch-signed mismatch share x premium-stretch gate; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zv.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    zp = _z(pl.col("iopv_premium"), W)
    gate = (zp.abs() >= GATE).cast(pl.Float64)
    return part.select((share * zv.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_dur_x_prem_stretch",
    mechanism=(
        "Executable migration against the live order stream, concentrated "
        "into stretched-gap rows: the trailing-300s share of rows where the "
        "touch-concentration 15s z-velocity sign and the ofi_15s z-sign "
        "disagree (the admitted touchconc_ofi_mismatch_dur, +0.1179 over "
        "four horizons), signed by the touch direction and emitted ONLY "
        "when the premium level is stretched (|z_300(iopv_premium)| >= "
        "1.5); non-stretched rows are exactly zero. When a large premium "
        "gap exists and the executable touch has been migrating against the "
        "live order stream for minutes, the displayed posture is not fed by "
        "flow and restoration economics are live, so resolution follows the "
        "costliest-to-maintain executable touch. The stretch gate "
        "concentrates the sample on rows where AP creation/redemption "
        "pressure is actually engaged. Predicted positive RankIC at "
        "15-900s; warm-up null, regime-gated rows exactly zero."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, iopv_premium",
    inspiration=(
        "iter-003 R11C direction 3: concentrating the admitted "
        "touchconc_ofi_mismatch_dur into the premium-stretch regime, "
        "following the R10C stretch-gating recipe."
    ),
    compute=compute,
)
