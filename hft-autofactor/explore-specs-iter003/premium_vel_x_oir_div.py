"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_oir_div: premium-flow DIVERGENCE -- z_300(iopv_velocity)
weighted by |z_300(oir)|, emitted ONLY when the two signs DISAGREE
(premium drifting against the book), exactly zero on agreement.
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
    """zv * |z_oir| * (sign(zv) != sign(z_oir)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zg = _z(pl.col("oir"), W)
    div = (zv.sign() != zg.sign()).cast(pl.Float64)
    return part.select((zv * zg.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_oir_div",
    mechanism=(
        "Unsupported premium drift -- premium velocity AGAINST the book: "
        "z_300(iopv_velocity) scaled by |z_300(oir)|, emitted ONLY when "
        "the two signs disagree. A premium that expands while the "
        "top-of-book is ask-heavy (or compresses while it is bid-heavy) "
        "has no ETF-side demand fuel: the displacement is either a stale "
        "anchor artifact (IOPV lagging a basket move) or a thin-quote "
        "wobble. In both cases the AP restoration trade is one-sided and "
        "unopposed -- creation sellers face no buy wall when they sell "
        "into the overpriced ETF, redemption buyers face no sell wall "
        "when they lift the underpriced one -- so the premium SNAPS BACK "
        "and the ETF mid reverts against the velocity direction. Value "
        "carries the velocity sign, hence the prediction is a NEGATIVE "
        "RankIC (reversion) concentrated at 15-300s. Agreement rows are "
        "exactly zero (backed displacements are the companion "
        "premium_vel_x_oir_agree's job; the two specs partition the "
        "sample, so their row sets are disjoint and their economics "
        "opposite). Distinct from the dead R2 iopv_vel_x_ofi_z product: "
        "that scored both episodes in one symmetric z; this isolates only "
        "the divergence tail where the reversion mechanics are clean."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R8-B family brief direction 2: premium moving AGAINST "
        "order flow -- the unbacked-displacement tail of the premium-flow "
        "joint distribution."
    ),
    compute=compute,
)
