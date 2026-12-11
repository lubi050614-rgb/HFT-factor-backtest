"""Explore-lane prototype spec (iter-003 R12, family R12D).

range_pos_accel_x_ofi15z_agree_15s: flow-regime-confirmed curvature of
envelope travel: the 15s acceleration (second difference) of day-range
position emitted only when z_300(ofi_15s) points the same way, weighted by
the flow-regime extremity. Premium-free curvature analog.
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
    """a15 * |z_300(ofi_15s)| gated on sign agree, else 0; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    a15 = v15.diff(LAG15)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (a15.sign() == zf.sign()).cast(pl.Float64)
    return part.select((a15 * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_ofi15z_agree_15s",
    mechanism=(
        "Flow-regime-confirmed curvature of envelope travel: the 15s "
        "acceleration (second difference) of the day-range position, "
        "emitted only when the trailing-300s book-delta flow regime "
        "z_300(ofi_15s) leans the same way as the curvature, weighted by "
        "the regime extremity. The admitted curvature lineage uses the oir "
        "gate alone (range_pos_accel_x_oir_agree_15s) and the dual oir+ofi "
        "triple; the single flow-regime leg isolates whether aggressive-"
        "flow conviction alone suffices to confirm convex envelope pushes. "
        "Acceleration with sustained bid-side book-delta flow is informed "
        "participants pressing harder toward stops (continuation); "
        "curvature against the flow regime is exactly zero. The round-9 "
        "raw single-flow gates died OOS-collapsed, so the gate and weight "
        "use the regime-z idiom. Predicted positive RankIC, strongest at "
        "15-60s with the lineage's 900s tail retained as a target."
    ),
    info_set="mid_px, ofi_15s",
    inspiration=(
        "iter-003 R12D brief direction 11: premium-free anchor extension -- "
        "curvature analog of the single-flow-leg agree gate on the "
        "range-position base."
    ),
    compute=compute,
)
