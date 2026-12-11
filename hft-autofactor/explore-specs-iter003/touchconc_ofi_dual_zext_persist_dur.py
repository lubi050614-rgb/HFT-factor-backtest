"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_ofi_dual_zext_persist_dur: combined-gate extremity persistence --
trailing share of rows where BOTH |z_300(touch-conc)| >= 1.5 AND
|z_300(ofi_15s)| >= 1.5 with matching signs; signed by the shared
direction. Minutes of dual-stretched regimes, not single-layer extremes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND joint share
GATE = 1.5  # per-layer |z_300| extremity threshold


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
    """sign(touch z) x joint share of dual-layer extremity rows."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    joint = (
        (zc.abs() >= GATE) & (zf.abs() >= GATE) & (zc.sign() == zf.sign())
    ).cast(pl.Float64)
    share = joint.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_dual_zext_persist_dur",
    mechanism=(
        "Dual-extreme persistence is structure squared: the "
        "trailing-300s share of rows where BOTH the executable display "
        "(|z_300(touch-concentration)| >= 1.5) and the live aggressor "
        "stream (|z_300(ofi_15s)| >= 1.5) are stretched beyond the "
        "structural threshold AT ONCE with matching signs, signed by "
        "the shared direction. The admitted touchconc_zext_persist_dur "
        "proved single-layer extremity persistence is re-posted "
        "commitment, not spoofing; this combined-gate substrate "
        "intersects it with an independent layer: when the executable "
        "pile AND the flow feeding it are BOTH far out on the same tail "
        "for minutes, display and arrival jointly certify the "
        "one-sidedness -- the highest-certainty continuation regime, "
        "and rarer than either single-layer persist. Predicted positive "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R13D brief direction (b): new duration substrate -- "
        "time share of a combined gate (two independent extremity "
        "gates holding simultaneously with a common sign)."
    ),
    compute=compute,
)
