"""Explore-lane prototype spec (iter-003 R8, family R8C).

near_high_fade_vel_60s: conditional derivative -- the 60s change of the
day-range position, emitted ONLY in the 60s aftermath of a near-day-high
print (position reached >= 0.8 of the envelope recently AND the day range
is mature). Rejection-vs-persistence dynamics right after the anchor touch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W_TOUCH = 20     # 20 x 3s rows = 60s recency window for the touch
W_VEL = 20       # 20 x 3s rows = 60s fade velocity
NEAR = 0.8       # position >= 0.8 counts as a near-high touch
MIN_RANGE = 0.005  # 5 ticks of day range before the anchor is meaningful
EPS = 1e-12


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
    """(pos - pos.shift(60s)) * I(recent near-high touch & mature range).

    Rows without a recent touch (or with an immature < 5-tick day range)
    are exactly zero; warm-up rows null.
    """
    mid = pl.col("mid_px")
    pos = _range_pos()
    rng = mid.cum_max() - mid.cum_min()
    recent_touch = pos.rolling_max(window_size=W_TOUCH, min_samples=W_TOUCH) >= NEAR
    mature = rng > MIN_RANGE
    gate = (recent_touch & mature).cast(pl.Float64)
    fade = pos - pos.shift(W_VEL)
    return part.select((fade * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="near_high_fade_vel_60s",
    mechanism=(
        "Post-touch resolution velocity at the day-high anchor: the 60s "
        "change of the day-range position measured in the immediate "
        "aftermath of a near-high print (position reached the top 20% of "
        "the envelope within the last 60s, and the day range already "
        "exceeds 5 ticks so the anchor is real, not opening noise). "
        "Anchoring theory says the day high concentrates resting sell "
        "interest (profit-taking benchmarks) just below and buy stops "
        "just above; the first minute AFTER the touch is when the "
        "resolution is decided. Positive values = price already drifting "
        "back down off the touch: rejection underway, the anchor held as "
        "resistance. Negative values = the position grinding higher "
        "through/along the touch: persistence at the stop cluster, "
        "breakout mechanics in progress. Rows away from the anchor are "
        "exactly zero -- mid-envelope drift carries no anchor-resolution "
        "content. This conditioning makes the factor a pure post-touch "
        "state variable, unlike the round-2-dead plain position delta "
        "(unconditional, IS-dead) and unlike the level factor itself "
        "(which says WHERE, not what happens NEXT after the touch)."
    ),
    info_set="mid_px",
    inspiration=(
        "iter-003 R8C family brief direction 2 (distance-to-extreme "
        "dynamics, rejection branch); stop-zone resolution after anchor "
        "touches; round-2 death map steered toward a CONDITIONED "
        "derivative rather than another unconditional position delta."
    ),
    compute=compute,
)
