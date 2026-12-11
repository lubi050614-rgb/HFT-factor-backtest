"""Explore-lane prototype spec (iter-003 R7C, family R7C).

microprice_dev_zjerk_ts_agree: timescale CONFIRMATION gate on
microprice_dev z-jerk. The fast 15s z-jerk amplified by the slow 60s
z-jerk magnitude, ONLY when both point the same direction. Weighted by |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z15 * |d3z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("microprice_dev"), W)
    # Fast 15s ladder
    dz15 = z - z.shift(LAG15)
    d2z15 = dz15 - dz15.shift(LAG15)
    d3z15 = d2z15 - d2z15.shift(LAG15)
    # Slow 60s ladder
    dz60 = z - z.shift(LAG60)
    d2z60 = dz60 - dz60.shift(LAG60)
    d3z60 = d2z60 - d2z60.shift(LAG60)
    agree = (d3z15.sign() == d3z60.sign()).cast(pl.Float64)
    return part.select((d3z15 * d3z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zjerk_ts_agree",
    mechanism=(
        "Timescale-confirmation jerk on the microprice deviation: the fast "
        "15s z-jerk of z_300(microprice_dev), amplified by the slow 60s "
        "z-jerk magnitude, emitted ONLY when both jerks point the same "
        "direction. The microprice deviation is the pressure-weighted pull "
        "away from the mid; when both the 15s and 60s jerk confirm a "
        "curvature break in the same direction against a stretched "
        "pressure regime (high |z|), the consensus marks a multi-horizon "
        "break in how the touch pressure gradient is evolving -- the "
        "pressure regime changed cadence at both the 15-second and "
        "60-second timescales simultaneously. This is higher-confidence "
        "than a single-timescale break because it rules out tick-level "
        "noise: a genuine regime switch in quoting pressure should be "
        "visible at both cadences. Rows where the two timescales disagree "
        "are exactly zero. Economically distinct from the oir and "
        "fullbook_imb variants: microprice_dev captures the "
        "size-weighted pressure pull, not pure book-shape imbalance."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7C family brief: jerk ts_agree applied to "
        "microprice_dev to capture cross-timescale curvature-break "
        "confirmation in the pressure gradient, a distinct economic "
        "dimension from book-imbalance bases."
    ),
    compute=compute,
)
