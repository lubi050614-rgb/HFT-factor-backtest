"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_bid_absorb_60s: one-sided touch absorption -- the trailing-300s z
of the BID touch queue size x (negative) 60s trade imbalance: sell
aggression exhausting itself against an unusually fat bid touch.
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
    """z(bid1_qty) x (-trade_imbalance_60s); warm-up null."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    z_bq = _z(bq, W)
    ti = pl.col("trade_imbalance_60s")
    return part.select((z_bq * (-ti)).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_bid_absorb_60s",
    mechanism=(
        "One-sided absorption at the executable level itself: the "
        "trailing-300s z of the BID touch queue size times the "
        "negated 60s trade imbalance. The event isolated is sell "
        "aggression (negative imbalance) meeting an unusually FAT bid "
        "queue right at the tradeable price: the displayed bid touch "
        "is the first and most visible line of defense, and when it is "
        "stretched while sellers aggress, the aggression must chew "
        "through unusually much resting size to move the price -- "
        "impact is blunted, sellers exhaust, and the path of least "
        "resistance turns up at 15-60s. When the bid touch is thin, "
        "the same selling walks straight through (factor near zero). "
        "The one-sided construction is the distinction from the "
        "symmetric wall sibling: it bets on the SPECIFIC co-occurrence "
        "of bid-side display strength and sell aggression, and it is "
        "the touch-level dual of the admitted hidden-bid absorption "
        "factor (which uses the beyond-L5 hidden share): displayed "
        "defense and hidden defense are different layers a seller must "
        "get through, and this is the visible one."
    ),
    info_set="bid1_qty, trade_imbalance_60s",
    inspiration=(
        "iter-003 R8-D family brief direction 4 (touch-size absorption, "
        "one-sided form); bid_absorb_x_sell precedent moved from the "
        "hidden layer to the displayed touch layer."
    ),
    compute=compute,
)
