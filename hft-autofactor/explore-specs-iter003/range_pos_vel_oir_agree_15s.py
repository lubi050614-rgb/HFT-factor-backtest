"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_pos_vel_oir_agree_15s: envelope-travel velocity CONFIRMED by the
touch: the 15s range-position velocity emitted only when the top-of-book
imbalance (oir) points the same way, amplified by |oir|. Quote-rebuild
direction corroborating the move through the anchored range.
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
    """v15 * |oir| when sign(v15)==sign(oir), else 0; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("oir")
    agree = (v15.sign() == flow.sign()).cast(pl.Float64)
    return part.select((v15 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_oir_agree_15s",
    mechanism=(
        "Confirmed envelope travel: the 15s velocity of the day-range "
        "position gated by touch-quote agreement. A price move through the "
        "anchored range means different things depending on whether the "
        "top-of-book is rebuilding in the same direction: position rising "
        "while the touch turns BID-heavy is quote-led confirmation -- "
        "market makers repositioning their quotes ahead of continuation "
        "(informed inventory intent), the same climb with an OFFER-heavy "
        "touch is price running ahead of quoting intent (exhaustion "
        "candidate). The strict sign-agreement gate keeps only the "
        "confirmed cell and zeroes conflict rows, and |oir| weights by "
        "the strength of the quote commitment. This is deliberately NOT "
        "the round-2-dead linear product (range_pos - 0.5) x flow, which "
        "mixed confirmed and conflicted rows and died IS-dead on both "
        "ofi_z and wdi channels; the agreement-gated VELOCITY (not level) "
        "product is a different statistical object. Touch base is oir per "
        "the round-6 lesson (wdi is a rho 0.86-0.90 surrogate; "
        "microprice_dev an oir surrogate)."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R8C family brief directions 1+3 (position velocity "
        "confirmed by short-window order flow); round-2 death of linear "
        "position x flow products steered toward agreement-gated velocity; "
        "oir as the live touch base per round-6 dedup lessons."
    ),
    compute=compute,
)
