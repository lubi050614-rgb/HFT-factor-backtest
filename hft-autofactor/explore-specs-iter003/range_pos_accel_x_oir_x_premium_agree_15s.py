"""Explore-lane prototype spec (iter-003 R11, family R11D).

range_pos_accel_x_oir_x_premium_agree_15s: book-supported curvature of
envelope travel WITH the premium drift -- agree twin of the div cell,
predicted positive.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s step for velocity and acceleration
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
    """a15 * |zo| * |zp| * 1[oir agrees] * 1[premium vel agrees]; null warm-up."""
    v15 = _range_pos().diff(LAG15)
    a15 = v15.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (a15.sign() == zo.sign()).cast(pl.Float64)
    prem_agree = (a15.sign() == zv.sign()).cast(pl.Float64)
    return part.select(
        (a15 * zo.abs() * zp.abs() * oir_agree * prem_agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_x_premium_agree_15s",
    mechanism=(
        "Premium-supported convex envelope travel: the 15s acceleration of "
        "day-range position, weighted by |z_300(oir)| x "
        "|z_300(iopv_premium)|, emitted only when the slow book regime "
        "z_300(oir) AND z_300(iopv_velocity) both lean with the curvature. "
        "Agree twin of the div cell: convex travel into the envelope that "
        "the premium flow itself validates is a fully-backed, fundamentally "
        "accompanied commitment (informed participants pushing harder with "
        "the IOPV gap moving with them), so continuation in the "
        "acceleration direction is predicted; the pair tests whether the "
        "contrarian div half or this supportive half carries the edge, as "
        "the div half did for fbi_lead x premium in round 10. Value carries "
        "the acceleration sign; predicted POSITIVE RankIC at 15-60s with "
        "the parent's 900s tail retained. Opposed-premium rows are exactly "
        "zero."
    ),
    info_set="mid_px, oir, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 2: agree twin of the "
        "contrarian-premium port onto the range_pos_accel curvature base."
    ),
    compute=compute,
)
