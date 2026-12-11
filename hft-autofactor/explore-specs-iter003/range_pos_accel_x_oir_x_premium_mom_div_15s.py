"""Explore-lane prototype spec (iter-003 R11, family R11D).

range_pos_accel_x_oir_x_premium_mom_div_15s: book-supported curvature of
envelope travel AGAINST the 60s premium momentum program; weighted by
|z_300(oir)| x |mom|; zero when the momentum program runs with the curvature.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s step for velocity and acceleration
M = 20       # 20 x 3s rows = 60s momentum window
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
    """a15 * |zo| * |mom| * 1[oir agrees] * 1[mom opposes]; null warm-up."""
    v15 = _range_pos().diff(LAG15)
    a15 = v15.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    oir_agree = (a15.sign() == zo.sign()).cast(pl.Float64)
    prem_div = (a15.sign() != mom.sign()).cast(pl.Float64)
    return part.select(
        (a15 * zo.abs() * mom.abs() * oir_agree * prem_div).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_x_premium_mom_div_15s",
    mechanism=(
        "Convex envelope travel against the premium program: the 15s "
        "acceleration of day-range position weighted by |z_300(oir)| x "
        "|mom|, where mom is the admitted 60s sign-persistence momentum of "
        "z_300(iopv_velocity) used as the OPPOSING leg; emitted only when "
        "the slow book regime supports the curvature while the minute-long "
        "premium momentum program runs the other way. Accelerating into "
        "the envelope opposed by a persistent fundamental drift is the "
        "pushing side spending its last commitment against an AP "
        "restoration program that has been assembling for a full minute -- "
        "over-extension that inverts. Value carries the acceleration sign; "
        "predicted NEGATIVE RankIC, strongest at 15-60s with the admitted "
        "parent curvature cell's 900s tail retained as a target. "
        "Momentum-agreeing rows are exactly zero."
    ),
    info_set="mid_px, oir, iopv_velocity",
    inspiration=(
        "iter-003 R11D family brief recipe 4: admitted premium momentum "
        "persistence base as the opposing leg on the range_pos_accel "
        "curvature base."
    ),
    compute=compute,
)
