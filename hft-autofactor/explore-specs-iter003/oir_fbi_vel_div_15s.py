"""Explore-lane prototype spec (iter-003 R8, family R8D).

oir_fbi_vel_div_15s: division form of cross-level divergence -- the 15s
z-velocity of the touch imbalance (oir) divided by (1 + |15s z-velocity
of the full-book imbalance|): touch-races-alone dominance.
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


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """zvel(oir) / (1 + |zvel(fbi)|); denominator >= 1, warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)
    vf = zf - zf.shift(LAG)
    return part.select((vo / (1.0 + vf.abs())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_vel_div_15s",
    mechanism=(
        "Touch-races-alone dominance: the 15s z-velocity of the touch "
        "imbalance divided by (1 + |the 15s z-velocity of the "
        "full-book imbalance|). The denominator is bounded below by 1, "
        "so the ratio is well-defined and its magnitude is maximal when "
        "the touch is moving at an extreme normalized speed while the "
        "broad book is QUIET. That configuration -- the executable tip "
        "racing without the queue following -- is the purest touch-led "
        "event: either informed urgency that the deeper layers have "
        "not yet repriced for (continuation as the book catches up) or "
        "an unsupported flicker that exhausts instantly; the sign of "
        "the touch velocity carries the direction. When the deep book "
        "is moving too (denominator grows), the event is a "
        "book-wide regime shift, already heavily covered by the "
        "imbalance family, and the ratio shrinks -- the division form "
        "therefore isolates exactly the touch-specific component of "
        "imbalance dynamics. Follows the admitted vel_accel_div "
        "division template, applied ACROSS levels instead of across "
        "derivatives."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R8-D family brief direction 3 (cross-level divergence "
        "in division form); the admitted oir_vel_accel_div_15s "
        "division template generalized from derivative-space to "
        "level-space."
    ),
    compute=compute,
)
