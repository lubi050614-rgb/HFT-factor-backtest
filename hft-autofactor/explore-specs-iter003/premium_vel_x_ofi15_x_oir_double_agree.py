"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_ofi15_x_oir_double_agree: BOTH flow lenses agree with premium
velocity -- book-state (oir) AND book-change flow (ofi_15s) -- the
double-confirmed subset of the round-8 champion.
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
    """zv * |zo| * |z(ofi_15s)| gated on both sharing zv sign; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((zv.sign() == zo.sign()) & (zv.sign() == zf.sign())).cast(pl.Float64)
    return part.select((zv * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ofi15_x_oir_double_agree",
    mechanism=(
        "Double-confirmed premium displacement: z_300(iopv_velocity) scaled "
        "by |z_300(oir)| AND |z_300(ofi_15s)|, emitted ONLY when BOTH flow "
        "lenses share the velocity sign. The two conditioners are "
        "economically distinct: oir is book STATE (where resting interest "
        "sits now), ofi_15s is book CHANGE flow (where order deltas are "
        "streaming in fast). State says the book is positioned for the "
        "move; flow says it is being rebuilt for the move right now. A "
        "premium displacement confirmed by both is the highest-conviction "
        "demand episode available from the quote side -- the programs "
        "widening the gap are transacting and repositioning "
        "simultaneously -- so the displacement continues at 15-60s before "
        "AP supply can assemble. This is the strict intersection of the "
        "two admitted single-gate agree factors; rows where EITHER lens "
        "disagrees (including state-agree/flow-divergence mixes) are "
        "exactly zero."
    ),
    info_set="iopv_velocity, oir, ofi_15s",
    inspiration=(
        "iter-003 R9B direction 13: intersecting the two round-8 premium "
        "agree gates (book-state oir + book-change-flow ofi_15s) into one "
        "double-confirmation cell."
    ),
    compute=compute,
)
