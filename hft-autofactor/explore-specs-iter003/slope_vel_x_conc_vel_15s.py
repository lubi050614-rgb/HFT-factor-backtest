"""Explore-lane prototype spec (iter-003 R8, family R8D).

slope_vel_x_conc_vel_15s: interaction -- the 15s z-velocity of the
book-shape regime x the 15s z-velocity of the touch-concentration
asymmetry: coherent structural repositioning (shape AND head moving
together) vs hollow shape moves the touch does not confirm.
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


def _touch_conc_asym() -> pl.Expr:
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """zvel(book_slope) x zvel(touch-conc asym); warm-up null."""
    zs = _z(pl.col("book_slope"), W)
    vs = zs - zs.shift(LAG)
    zt = _z(_touch_conc_asym(), W)
    vt = zt - zt.shift(LAG)
    return part.select((vs * vt).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="slope_vel_x_conc_vel_15s",
    mechanism=(
        "Coherent vs hollow structural moves: the product of two "
        "independent 15s normalized velocities -- the book-shape "
        "regime (book_slope) and the touch-concentration asymmetry. "
        "When the depth curve is reshaping AND the executable head is "
        "migrating one-sided AT THE SAME TIME (large |product|), the "
        "repositioning is coherent across layers: a genuine structural "
        "shift where shape and queue placement confirm each other, "
        "which real liquidity programs produce and which resolves in "
        "the migration direction. When the shape is moving fast but "
        "the touch head is NOT migrating (product near zero), the "
        "shape move is hollow -- curve reshaping unconfirmed by the "
        "levels that actually trade, the footprint of display-level "
        "engineering (layering/spoofing) rather than commitment. When "
        "the two velocities agree in sign the move is doubly "
        "confirmed; when they oppose, one layer is actively "
        "contradicting the other. Neither velocity alone conditions on "
        "the other; the cross-layer confirmation is the new content, "
        "and both inputs are derivatives, keeping the form out of the "
        "dead static-shape class."
    ),
    info_set="book_slope, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R8-D family brief direction 5 (book_slope velocity, "
        "not level) crossed with direction 1 (touch concentration "
        "dynamics); spoofing-vs-real cross-layer confirmation; shape "
        "levels dead, shape x book-state interactions live."
    ),
    compute=compute,
)
