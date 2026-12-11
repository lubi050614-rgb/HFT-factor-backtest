"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_flow_backing_depth: premium-velocity agree gate weighted by DEEP
commitment -- the z of the 5-level depth imbalance, reserves rather than
just the displayed touch.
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


def _depth5_imb() -> pl.Expr:
    """(depth_bid5 - depth_ask5)/(depth_bid5 + depth_ask5); null on empty."""
    b = pl.col("depth_bid5").cast(pl.Float64)
    a = pl.col("depth_ask5").cast(pl.Float64)
    return (
        pl.when((b + a) > 0.0)
        .then((b - a) / (b + a))
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |z(depth5 imbalance)| gated on shared sign; warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zd = _z(_depth5_imb(), W)
    agree = (zv.sign() == zd.sign()).cast(pl.Float64)
    return part.select((zv * zd.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_flow_backing_depth",
    mechanism=(
        "Backed by reserves, not just display: z_300(iopv_velocity) scaled "
        "by |z of the 5-level depth imbalance|, emitted ONLY when the deep "
        "top-5 reserve skew shares the premium velocity's sign. The "
        "round-8 premium agree champion conditioned on oir -- the single "
        "top level -- whereas this conditions on the five visible levels "
        "of resting size: commitment a full queue deep. A premium "
        "expanding while the 5-level reserve pool is unusually bid-skewed "
        "has absorption stacked behind the move in quantity, not just at "
        "the touch; restorative AP flow must exhaust a real depth "
        "gradient, so the displacement continues at 15-300s. The cross-"
        "level distinction matters: depth-5 skew moves more slowly than "
        "the top-of-book ratio and filters out touch-only spoof pulses, "
        "isolating the reserve-backed subset of premium drifts. Rows with "
        "opposite or neutral reserves are exactly zero."
    ),
    info_set="iopv_velocity, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 10: premium velocity agree gate with deep "
        "commitment (5-level depth imbalance z) as the conditioner instead "
        "of the top-of-book ratio."
    ),
    compute=compute,
)
