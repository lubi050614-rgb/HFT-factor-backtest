"""Explore-lane prototype spec (iter-003 R8, family R8D).

slope_extreme_revert_15s: hard 1.5sigma-gated REVERSAL of the book-shape
regime -- minus the 15s z-velocity of z_300(book_slope), emitted only
when the shape regime is stretched beyond 1.5sigma (extreme depth-curve
shape decaying back to normal).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """-dz_slope * |z_slope| * (|z_slope|>=1.5); warm-up null.

    Sub-threshold rows are exactly zero; within the gated regime the
    reversion bet scales with |z|.
    """
    z = _z(pl.col("book_slope"), W)
    dz = z - z.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((-dz * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="slope_extreme_revert_15s",
    mechanism=(
        "Decay of a stretched depth-curve shape: minus the 15s "
        "z-velocity of z_300(book_slope), weighted by |z|, emitted "
        "only when the shape regime is stretched beyond 1.5sigma "
        "(two-sided gate); sub-threshold rows are exactly zero. "
        "book_slope measures how fast depth accumulates away from the "
        "touch; an extreme shape regime is usually ENGINEERED -- "
        "spoof-like layering creates an artificially steep curve, "
        "iceberg programs create an artificially flat one -- and such "
        "shapes are unstable because the size maintaining them is "
        "display, not commitment. Betting against the velocity of a "
        "stretched shape regime is therefore a bet that the engineered "
        "structure is unwinding: the layered size is being pulled or "
        "the hollow curve is being refilled, and the price posture the "
        "shape was projecting (cushioning on one side, vacuum on the "
        "other) dissolves within seconds. This is the REVERSAL dual of "
        "shape dynamics: the admitted/attempted shape factors measured "
        "velocity or level-vs-velocity tension; none bets on extreme "
        "shape DECAY, which is the spoof-withdrawal question."
    ),
    info_set="book_slope",
    inspiration=(
        "iter-003 R8-D family brief direction 5 (book_slope velocity/"
        "reversal, slope extremes decaying); spoofing-vs-real depth "
        "construction (engineered shapes decay); round-6 1.5sigma "
        "two-sided gate live."
    ),
    compute=compute,
)
