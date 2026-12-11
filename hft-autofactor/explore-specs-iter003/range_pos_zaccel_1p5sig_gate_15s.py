"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_pos_zaccel_1p5sig_gate_15s: HARD TWO-SIDED 1.5sigma gate on the
z-acceleration of the anchored day-range position: the 15s z-acceleration
of z_300(range_pos) emitted only when |z| >= 1.5, weighted by |z|.
Curvature of envelope travel fires only in genuinely stretched positional
regimes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG = 5    # 5 x 3s rows = 15s lookback for velocity and acceleration
EPS = 1e-12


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
    """d2z * |z| * (|z|>=1.5); two-sided gate; warm-up null.

    Rows below 1.5sigma are exactly zeroed; within the gated regime the
    signal scales with |z|.
    """
    z = _z(_range_pos(), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((d2z * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_zaccel_1p5sig_gate_15s",
    mechanism=(
        "Threshold-gated curvature of envelope travel: the 15s z-"
        "acceleration of z_300(day-range position), weighted by |z|, "
        "emitted only when the positional regime is stretched beyond "
        "1.5sigma of its own trailing 300s distribution. The behavioral "
        "anchor logic of mid_day_range_pos (round-1 champion) says the "
        "envelope extremes are where stops cluster and benchmarks anchor; "
        "the acceleration asks whether the approach to (or retreat from) "
        "those zones is INTENSIFYING right now. Round-6's threshold sweep "
        "established that 1.5sigma two-sided gates keep signal while 3sigma "
        "kills the sample; the gate confines the noisy curvature statistic "
        "to rows where the position is already unusual, where curvature "
        "means a fresh commitment into or out of the anchor zone rather "
        "than mid-range chop. Positive d2z in a stretched-high regime = "
        "convex final approach into the day-high stop cluster; negative "
        "d2z in a stretched-low regime = concave breakdown into support. "
        "Sub-1.5sigma rows are exactly zero: mid-envelope curvature is "
        "treated as quoting noise with no anchoring content."
    ),
    info_set="mid_px",
    inspiration=(
        "iter-003 R8C family brief direction 1 (range-position "
        "acceleration, gated form); round-6 threshold sweep (1.5sigma "
        "live, 3sigma dead) and round-7 R7D 1.5sigma gates on oir/"
        "microprice z-acceleration; round-1 mid_day_range_pos supplies "
        "the anchoring rationale."
    ),
    compute=compute,
)
