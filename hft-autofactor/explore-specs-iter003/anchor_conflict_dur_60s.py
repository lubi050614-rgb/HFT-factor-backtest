"""Explore-lane prototype spec (iter-003 R9, family R9D).

anchor_conflict_dur_60s: trailing-60s DURATION of the conflict regime --
the share of rows whose range-position velocity sign disagrees with the oir
sign, given the direction of the concurrent 60s position drift. Persistent
price-vs-touch disagreement = exhaustion building against the drift.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5   # 5 x 3s rows = 15s velocity
LAG60 = 20  # 20 x 3s rows = 60s velocity and share window
WSHARE = 20  # 20 x 3s rows = 60s trailing share window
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
    """share(conflict rows, 60s) x sign(60s velocity); warm-up null.

    Conflict = v15 and oir strictly opposite signs (product < 0); zero
    velocity or zero oir rows are NOT counted as conflict.
    """
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    v60 = pos.diff(LAG60)
    flow = pl.col("oir")
    conflict = ((v15 * flow) < 0.0).cast(pl.Float64)
    share = conflict.rolling_mean(window_size=WSHARE, min_samples=WSHARE)
    return part.select((share * v60.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="anchor_conflict_dur_60s",
    mechanism=(
        "Conflict-regime duration: the trailing-60s SHARE of snapshots in "
        "which the range-position velocity and the touch imbalance point in "
        "strictly opposite directions, signed by the concurrent 60s "
        "position drift. This is the regime-level aggregate of the "
        "row-level divergence cell: instead of scoring each conflict "
        "snapshot, it measures how LONG the market has been traveling "
        "against its own touch. A minute-plus of sustained price-vs-quote "
        "disagreement is exhaustion actively building -- the pushing side "
        "keeps moving price while market makers keep rebuilding against it, "
        "loading the fade; a low share means travel and quoting intent are "
        "coherent (healthy trend). Positive values = conflict accumulated "
        "during UPWARD drift (fade-down expectation), negative = conflict "
        "during downward drift (bounce expectation), so the two exhaustion "
        "regimes are separable in one signed column. Share/duration forms "
        "are the project's live ratio-form family (raw magnitudes die, "
        "occupancy survives) and the 60s clock targets the 15-300s "
        "resolution horizons."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 12: conflict-regime duration; "
        "row-level divergence cell aggregated to a trailing share, ratio/"
        "occupancy meta-lesson (shares live where magnitudes die)."
    ),
    compute=compute,
)
