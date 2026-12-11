"""Explore-lane prototype spec (iter-003 R12, family R12D).

dev_open_x_range_pos_zvel_div_15s: cross-anchor exhaustion -- the 15s
z-velocity of deviation-from-open times |15s z-velocity of day-range
position|, emitted only when the two signs DISAGREE (agreement rows exactly
zero). Signed by the dev-open leg; predicted NEGATIVE RankIC.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s z-velocity step
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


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
    """signed dev-open zvel x |range-pos zvel| on sign-DISAGREE rows only."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    zd = _z(dev, W)
    vd = zd - zd.shift(LAG15)
    zr = _z(_range_pos(), W)
    vr = zr - zr.shift(LAG15)
    div = (vd.sign() != vr.sign()).cast(pl.Float64)
    return part.select((vd * vr.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_x_range_pos_zvel_div_15s",
    mechanism=(
        "Cross-anchor exhaustion: the 15s z-velocity of deviation-from-open "
        "times the magnitude of the 15s z-velocity of day-range position, "
        "emitted only when the two signs DISAGREE (agreement rows are "
        "exactly zero). The two anchors are near-twins in level, so a "
        "disagreement between their z-velocities is the informative event: "
        "the open anchor still stretching while the envelope position "
        "compresses back means price is holding away from the opening "
        "consensus without making envelope progress -- a move running on "
        "fumes that reverts toward the anchor; the mirror cell is a "
        "below-open compression against a rising envelope. The value is "
        "signed by the dev-open leg (the fading anchor), so the reversion "
        "hypothesis is NEGATIVE RankIC at 15-300s: positive values precede "
        "down-moves, negative values precede rebounds. Premium-free."
    ),
    info_set="mid_px, open_px",
    inspiration=(
        "iter-003 R12D brief direction 13: premium-free anchor extension -- "
        "cross-anchor disagreement between the open anchor and the range "
        "edge, signed product form."
    ),
    compute=compute,
)
