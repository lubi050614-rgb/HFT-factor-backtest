"""Explore-lane prototype spec (iter-003 R9, family R9C).

deep_zvel_persistence_60s: trailing-60s SIGN-PERSISTENCE of the full-book
imbalance z-velocity -- how consistently the patient reserves have held one
direction over the last minute (direction x consistency).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
PWIN = 20  # 20 x 3s rows = 60s persistence window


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
    """z_300( mean_60s( sign( zvel15(fbi) ) ) ); warm-up null."""
    zf = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(VEL)  # deep z-velocity (15s)
    persist = vf.sign().rolling_mean(window_size=PWIN, min_samples=PWIN)
    return part.select(_z(persist, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="deep_zvel_persistence_60s",
    mechanism=(
        "Patient reserves holding one side: the trailing-60s mean of the "
        "SIGN of the full-book imbalance z-velocity, regime-normalized. "
        "Averaging the signed direction over a minute collapses to a "
        "value in [-1, 1] whose magnitude is the fraction of snapshots "
        "the deep book kept moving one way and whose sign is which side "
        "-- direction times consistency in one number. A full-book that "
        "stays persistently bid-heavy (value near +1) is quiet, "
        "one-sided accumulation by patient programs that are not "
        "churning with the tape; such sustained reserve pressure tends "
        "to surface at the touch and carry price over minutes. An "
        "oscillating deep book (value near 0) is two-sided noise with no "
        "committed edge. Unlike a level or a single velocity, this "
        "measures the DURABILITY of the deep directional regime, a "
        "distinct slow-state axis. Strictly trailing."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 10 (persistence of the "
        "deep-book z-velocity -- patient reserves staying one-sided)."
    ),
    compute=compute,
)
