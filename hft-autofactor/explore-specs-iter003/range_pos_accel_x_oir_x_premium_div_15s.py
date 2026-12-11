"""Explore-lane prototype spec (iter-003 R11, family R11D).

range_pos_accel_x_oir_x_premium_div_15s: book-supported curvature of envelope
travel AGAINST the premium drift -- convex exhaustion at the range edge;
zero when premium supports the curvature.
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
    """a15 * |zo| * |zp| * 1[oir agrees] * 1[premium vel opposes]; null warm-up."""
    v15 = _range_pos().diff(LAG15)
    a15 = v15.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (a15.sign() == zo.sign()).cast(pl.Float64)
    prem_div = (a15.sign() != zv.sign()).cast(pl.Float64)
    return part.select(
        (a15 * zo.abs() * zp.abs() * oir_agree * prem_div).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_x_premium_div_15s",
    mechanism=(
        "Convex exhaustion at the envelope's edge: the 15s acceleration of "
        "day-range position, weighted by |z_300(oir)| x "
        "|z_300(iopv_premium)|, emitted only when the slow book regime "
        "z_300(oir) leans with the curvature while z_300(iopv_velocity) "
        "drifts against it. Ports the round-10 contrarian recipe onto the "
        "admitted range_pos_accel lineage (range_pos_accel_x_oir_x_ofi_"
        "triple_15s +0.1354): accelerating travel into the envelope with "
        "book-side fuel but premium flow opposing is the pushing side "
        "spending its last commitment while AP restoration queues against "
        "the move -- over-extension that inverts. Value carries the "
        "acceleration sign; predicted NEGATIVE RankIC, strongest at 15-60s "
        "with the parent's 900s tail retained as a target. Premium-"
        "supporting rows are exactly zero."
    ),
    info_set="mid_px, oir, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 2: contrarian-premium port onto "
        "the admitted range_pos_accel curvature base."
    ),
    compute=compute,
)
