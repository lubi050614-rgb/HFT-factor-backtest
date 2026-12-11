"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_div_x_slope_agree: unsupported premium (velocity AGAINST oir) while the
book shape is unusually FLAT near the touch (hollow tradeable zone) -- shape
confirms the drift is unsupported, strongest fade.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |zo| * hollow-slope weight, gated on sign divergence."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zs = _z(pl.col("book_slope"), W)
    div = (zv.sign() != zo.sign()).cast(pl.Float64)
    hollow = pl.when(zs < 0.0).then(-zs).otherwise(pl.lit(0.0))
    return part.select((zv * zo.abs() * div * hollow).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_div_x_slope_agree",
    mechanism=(
        "Shape confirms the drift is unsupported: z_300(iopv_velocity) "
        "scaled by |z_300(oir)| and by how much flatter-than-usual the "
        "book shape is, emitted ONLY when the premium drifts AGAINST the "
        "top-of-book (the reverting divergence cell). The engine "
        "book_slope is the mean OLS slope of ln(cumulative depth) vs "
        "distance from mid across both sides: an unusually LOW slope "
        "means cumulative depth grows slowly near the price -- displayed "
        "size parked far from the touch, a hollow tradeable zone. An "
        "unsupported premium drifting through a hollow shape has neither "
        "continuation fuel (no aligned resting interest anywhere near the "
        "price) nor restorative resistance: when AP creation/redemption "
        "hits, the impact is large and the snap-back completes fast. The "
        "flatness weight (-z when z < 0, else exactly 0) makes rows with "
        "steep or neutral shape exactly zero, so the factor isolates "
        "divergence episodes inside hollow books. Value carries the "
        "velocity sign; prediction is NEGATIVE RankIC at 15-300s."
    ),
    info_set="iopv_velocity, oir, book_slope",
    inspiration=(
        "iter-003 R9B direction 12: premium-flow divergence cell x "
        "book-shape state (price-depth profile flatness) -- shape as the "
        "second witness that the drift is unsupported."
    ),
    compute=compute,
)
