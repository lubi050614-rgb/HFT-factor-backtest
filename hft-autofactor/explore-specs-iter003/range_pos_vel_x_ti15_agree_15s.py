"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_x_ti15_agree_15s: champion form with the TRADE-imbalance
conditioner: 15s range-position velocity emitted only when the 15s trade
imbalance points the same way, amplified by |trade_imbalance_15s|.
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
    """v15 * |ti15| when sign(v15)==sign(ti15), else 0; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("trade_imbalance_15s")
    agree = (v15.sign() == flow.sign()).cast(pl.Float64)
    return part.select((v15 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_ti15_agree_15s",
    mechanism=(
        "Trade-flow-confirmed envelope travel: the 15s range-position "
        "velocity gated by agreement with the 15s signed TRADE imbalance "
        "(aggressor buy vs sell volume), weighted by |ti15|. The round-8 "
        "champion used the quote-side oir; ti15 conditions on the executed "
        "side of the market instead -- the third conditioner channel "
        "(book-state oir, book-delta ofi_15s, trade-flow ti15) in the R9D "
        "matrix, and ti15 was a live conditioner on the premium family in "
        "round 8 (premium_vel_x_ti15_agree). Envelope travel in the "
        "direction of net aggressor buying is travel paid for by real "
        "marketable orders (continuation candidate); travel against the "
        "aggressor flow is zeroed as unsupported. Comparing this cell "
        "against the oir- and ofi-gated twins tells the round which "
        "information channel -- quotes, book deltas, or trades -- carries "
        "the confirmation edge on anchored moves."
    ),
    info_set="mid_px, trade_imbalance_15s",
    inspiration=(
        "iter-003 R9D family brief direction 9: trade-imbalance "
        "conditioner on the champion form; round-8 premium family showed "
        "ti15 is a live conditioner channel."
    ),
    compute=compute,
)
