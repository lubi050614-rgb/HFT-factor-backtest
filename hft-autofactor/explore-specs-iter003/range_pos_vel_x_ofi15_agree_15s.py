"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_x_ofi15_agree_15s: the round-8 champion agree-gate form with
the FLOW conditioner instead of the book-state one: 15s range-position
velocity emitted only when the 15s order-flow imbalance points the same way,
amplified by |ofi_15s|.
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
    """v15 * |ofi_15s| when sign(v15)==sign(ofi_15s), else 0; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("ofi_15s")
    agree = (v15.sign() == flow.sign()).cast(pl.Float64)
    return part.select((v15 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_ofi15_agree_15s",
    mechanism=(
        "Flow-confirmed envelope travel: the 15s velocity of the day-range "
        "position gated by agreement with the 15s ORDER-FLOW imbalance "
        "(book-delta flow), weighted by |ofi_15s|. Round 8 admitted the "
        "same velocity gated by the book-STATE conditioner oir; this swaps "
        "the conditioner for the fast flow leg, testing whether the live "
        "agree-gate cell is driven by quoting intent (oir) or by executed/"
        "book-delta flow (ofi_15s) -- ofi is the aggressor-side flow "
        "counterpart and rounds 2/3 showed ofi_15s z-derivatives live in "
        "their own right. Position rising with net positive book-delta "
        "flow = travel backed by fresh demand (continuation); conflict "
        "rows (travel on opposite flow) are exactly zero. Distinct row "
        "selection from the oir-champion: oir and ofi_15s disagree on a "
        "substantial share of rows (quote-led vs flow-led episodes), so "
        "the retained event set -- and the economic question -- differs."
    ),
    info_set="mid_px, ofi_15s",
    inspiration=(
        "iter-003 R9D family brief direction 2: champion form with the "
        "flow conditioner; round-8 live agree-gate on velocity plus the "
        "round-2/3 evidence that ofi_15s is a live conditioner channel."
    ),
    compute=compute,
)
