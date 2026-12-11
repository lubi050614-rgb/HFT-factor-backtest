"""Explore-lane prototype spec (iter-003 R7A, family R7A).

lastgap_zaccel_ts_agree: timescale CONFIRMATION gate on the last-mid gap
z-acceleration. Fast 15s z-acceleration amplified by slow 60s
z-acceleration magnitude, ONLY when both accelerations agree in direction;
zero on disagreement. Weighted by |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20

#: SSE ETF minimum price increment (e.g. 588000): 0.001 RMB per tick
TICK = 0.001


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _lastgap() -> pl.Expr:
    """(last_px - mid_px) / TICK in ticks; positive = buyer aggression."""
    return (pl.col("last_px") - pl.col("mid_px")) / TICK


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(_lastgap(), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="lastgap_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on aggressor-side trade "
        "pressure: the fast 15s z-acceleration of z_300(last-mid gap in "
        "ticks), amplified by the slow 60s z-acceleration magnitude, "
        "emitted ONLY when both accelerations point the same direction. "
        "The gap (last minus mid, in ticks) is the fastest directional "
        "microstructure signal: positive = buyer lifted ask, negative = "
        "seller hit bid. Its z-acceleration isolates INTENSIFYING one-"
        "sided trade-through pressure from steady-state aggression. When "
        "BOTH 15s and 60s curvature agree while the aggressor regime is "
        "already stretched versus its 300s norm (high |z|), the multi-"
        "horizon consensus marks a mature acceleration -- the rate of "
        "new marketable flow is itself increasing at both second and "
        "minute scales, costlier to fake than a single-scale burst. "
        "Impact of freshly committed aggression is front-loaded: "
        "confirmed multi-horizon acceleration continues in its direction "
        "at 15-60s before the book absorbs. Disagreement rows are "
        "exactly zero: cross-timescale curvature conflict in trade-"
        "through is noise. Distinct from lastgap_zaccel_extreme_15s "
        "(round-6, single-scale acceleration x |z|): that fires on any "
        "nonzero curvature; this requires strict timescale agreement, "
        "isolating only unambiguous multi-horizon aggressor intensification."
    ),
    info_set="last_px, mid_px",
    inspiration=(
        "iter-003 R7A family brief direction 1: extend the zaccel_ts_agree "
        "gate to the lastgap base. The round-5/6 z-acceleration products "
        "on this base were strong (lastgap_zaccel_extreme, lastgap_zjerk), "
        "but the timescale-confirmation gate has not yet been applied to "
        "trade-through pressure."
    ),
    compute=compute,
)
