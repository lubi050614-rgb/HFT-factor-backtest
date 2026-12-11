"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_triple_agree_15s: double-confirmed subset of the round-8
champion: 15s range-position velocity emitted only when BOTH oir and
ofi_15s point the same way as the travel, weighted by |oir| x |ofi_15s|.
Quote-state and book-delta flow agreeing on the same envelope move.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """v15 * |oir| * |ofi_15s| when v15, oir, ofi_15s all share sign.

    Conflict rows exactly 0; warm-up rows null.
    """
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    oir = pl.col("oir")
    ofi = pl.col("ofi_15s")
    agree = ((v15.sign() == oir.sign()) & (v15.sign() == ofi.sign()))
    return part.select(
        (v15 * oir.abs() * ofi.abs() * agree.cast(pl.Float64)).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_triple_agree_15s",
    mechanism=(
        "Double-confirmed envelope travel: the 15s range-position "
        "velocity emitted only when the touch-quote regime (oir) AND the "
        "fast book-delta flow (ofi_15s) BOTH point the same way as the "
        "travel, weighted by the product of their magnitudes. The round-8 "
        "champion gated on oir alone; requiring the independent flow leg "
        "to concur isolates the episodes where quoting intent and "
        "aggressor flow are coherent -- market makers repositioning the "
        "touch AND one-sided flow arriving simultaneously, the "
        "highest-conviction continuation cell. Episodes where the touch "
        "agrees but flow disagrees (or vice versa) are exactly zero: "
        "single-leg confirmation is the known live cell, this tests "
        "whether the double-confirmed subset concentrates the signal "
        "further (round 7's multi-scale consensus logic applied across "
        "conditioner channels instead of timescales). The product weight "
        "keeps only rows where BOTH commitments are strong."
    ),
    info_set="mid_px, oir, ofi_15s",
    inspiration=(
        "iter-003 R9D family brief direction 4: triple-agreement cell of "
        "the champion; round-7 multi-scale consensus lesson (3-scale beat "
        "2-scale) reapplied as cross-conditioner consensus."
    ),
    compute=compute,
)
