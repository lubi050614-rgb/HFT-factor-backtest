"""Explore-lane prototype spec (iter-003 R10, family R10A).

range_pos_accel_x_oir_x_ofi_triple_15s: dual-flow-confirmed curvature of
envelope travel -- the 15s acceleration of day-range position gated on
z_300(oir) AND z_300(ofi_15s) both agreeing. Upgrade of the admitted
range_pos_accel_x_oir_agree_15s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s step for velocity and acceleration
W = 100      # 100 x 3s rows = 300s trailing z window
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
    """a15 * |z_oir| * |z_ofi15| gated on all three sharing sign; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    a15 = v15.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((a15.sign() == zo.sign()) & (a15.sign() == zf.sign())).cast(pl.Float64)
    return part.select((a15 * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_accel_x_oir_x_ofi_triple_15s",
    mechanism=(
        "Dual-flow-confirmed curvature of envelope travel: the 15s "
        "acceleration (second difference) of the day-range position, emitted "
        "only when the slow book regime z_300(oir) AND the fast book-delta "
        "flow z_300(ofi_15s) both point the same way as the acceleration, "
        "weighted by both magnitudes. Round 9 admitted the single-gate "
        "parent range_pos_accel_x_oir_agree_15s (+0.1195 at 15s, four "
        "horizons including 900s); this adds the independent fast-flow leg "
        "that turned the sibling velocity triple into a parent-replacing "
        "upgrade. Position accelerating WITH a bid-heavy regime and "
        "concurrent bid-side book-delta flow is a convex, fully-backed "
        "commitment into the envelope's edge -- informed participants "
        "pushing harder as they approach stops -- while single-legged or "
        "conflicted curvature is exactly zero. The value carries the "
        "acceleration sign; predicted positive RankIC, strongest at 15-60s "
        "with the parent's 900s tail retained as a target."
    ),
    info_set="mid_px, oir, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 3: dual-flow-gate upgrade of "
        "the admitted range_pos_accel_x_oir_agree_15s; round-9 "
        "double-confirmation recipe that replaced the range-position "
        "velocity parent at rho 0.981 with higher t."
    ),
    compute=compute,
)
