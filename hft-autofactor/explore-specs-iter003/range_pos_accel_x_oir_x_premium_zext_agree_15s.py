"""Explore-lane prototype spec (iter-003 R11, family R11D).

range_pos_accel_x_oir_x_premium_zext_agree_15s: book-supported curvature of
envelope travel still ACCELERATING into a maximally stretched premium
(|z_300(iopv_premium)| >= 1.5, same sign) -- convex over-extension at the
range edge; zero otherwise.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s step for velocity and acceleration
EXT = 1.5    # sigma threshold for premium stretch (1.5 live, 3 dead)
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
    """a15 * |zo| * |zp| * 1[oir agrees, |zp|>=1.5, signs agree]; null warm-up."""
    v15 = _range_pos().diff(LAG15)
    a15 = v15.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (a15.sign() == zo.sign()).cast(pl.Float64)
    gate = ((zp.abs() >= EXT) & (a15.sign() == zp.sign())).cast(pl.Float64)
    return part.select(
        (a15 * zo.abs() * zp.abs() * oir_agree * gate).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_x_premium_zext_agree_15s",
    mechanism=(
        "Convex over-extension at the range edge: the 15s acceleration of "
        "day-range position weighted by |z_300(oir)| x "
        "|z_300(iopv_premium)|, emitted only when the slow book regime "
        "supports the curvature, the premium LEVEL is stretched beyond 1.5 "
        "sigma, and the acceleration pushes further INTO the stretch (same "
        "sign). The day-anchor still accelerating while the premium sits "
        "maximally extended is the sharpest statement that the push has "
        "outrun the fundamental gap: AP restoration economics are most "
        "acute exactly here, and the admitted parent curvature cell's "
        "continuation edge should invert under the stretched-premium "
        "regime. Threshold follows the round-6/7 calibration (1.5-sigma "
        "live, 3-sigma dead). Value carries the acceleration sign; "
        "predicted NEGATIVE RankIC at 15-300s. All other rows are exactly "
        "zero."
    ),
    info_set="mid_px, oir, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 3: premium-stretch extremity "
        "regime signed by range-position curvature (acceleration base of "
        "the admitted range_pos_accel lineage)."
    ),
    compute=compute,
)
