"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zext_x_wdi_agree: EXTREME touch-concentration level (|z_300| >=
1.5) carrying its own sign, weighted by |z_300(wdi)| and emitted only when
the 5-level depth-weighted imbalance shares the extremity's sign. The wdi
counterpart of the admitted oir/ofi extremity gates.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """zc * |z_wdi| gated on |zc|>=1.5 AND wdi sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zw = _z(pl.col("wdi"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    agree = (zc.sign() == zw.sign()).cast(pl.Float64)
    return part.select((zc * zw.abs() * ext * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zext_x_wdi_agree",
    mechanism=(
        "Depth-weighted confirmation of extreme queue-piling: the touch-"
        "concentration asymmetry z-score itself emitted ONLY when it is "
        "stretched beyond 1.5sigma and z_300(wdi) shares the extremity's "
        "sign, weighted by |z_300(wdi)|; sub-threshold or conflicting "
        "rows are exactly zero. The admitted touch_conc_zext_x_oir_agree "
        "splits real-vs-spoof extremes with the top-of-book regime, and "
        "the ofi sibling does it with aggressor flow; wdi is the third "
        "lens, asking whether the full five-level queue MASS leans with "
        "the extreme touch. An extreme one-sided best price whose near-"
        "book mass leans the same way is committed interest stacked "
        "behind the display, so the extremity CONTINUES in its own sign "
        "direction. Predicted positive RankIC at 15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, wdi",
    inspiration=(
        "iter-003 R12B direction 1 extended to the extremity axis: the "
        "wdi lens completes the oir/ofi/wdi confirmation set on "
        "touch-concentration extremes."
    ),
    compute=compute,
)
