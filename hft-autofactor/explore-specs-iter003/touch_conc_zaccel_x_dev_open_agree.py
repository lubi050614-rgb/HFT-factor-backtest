"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_dev_open_agree: second difference of the
touch-concentration z-score, weighted by |z_300(deviation from the day's
open in bps)| and emitted only when the open-anchor stretch shares the
acceleration's sign. Anchor-state lens on the acceleration axis.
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
    """zaccel * |z_dev_open| gated on sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    zd = _z(dev, W)
    agree = (za.sign() == zd.sign()).cast(pl.Float64)
    return part.select((za * zd.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_dev_open_agree",
    mechanism=(
        "Acceleration extending the open-anchor stretch: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by |z_300(deviation from the "
        "day's open, bps)| and emitted ONLY when the stretch shares the "
        "acceleration's sign; conflicting rows are exactly zero. The "
        "open is a slow anchor: an unbacked stretch from it accumulates "
        "reversion pressure at LONG horizons, which is what the admitted "
        "anchor-level factor owns. This cell owns the fast opposite "
        "case: when the stretch from the open is unusually displaced AND "
        "executable queue curvature is still compounding FURTHER in the "
        "stretch direction, informed commitment is actively pushing "
        "price away from the anchor rather than drifting, and at short "
        "horizons the fresh piling dominates the slow anchor pull. "
        "Predicted positive RankIC at 15-60s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, mid_px, open_px",
    inspiration=(
        "iter-003 R13B direction (a): dev_from_open states as third "
        "lens on the touch acceleration axis -- the anchor-stretch "
        "state mirroring the admitted wdi-agree construction."
    ),
    compute=compute,
)
