"""Explore-lane prototype spec (iter-003 R7D, family R7D).

microprice_dev_zjerk_1p5sig_gate_15s: HARD TWO-SIDED 1.5sigma gate on the
microprice-deviation z-JERK (3rd difference). The 15s z-jerk (d3z) of
z_300(microprice_dev) emitted ONLY when |z|>=1.5, zeroed below; weighted
by |z| within the gated regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * |z| * (|z|>=1.5) on microprice_dev; two-sided gate; warm-up null.

    The jerk is the 3rd difference (rate of change of acceleration).
    Warm-up rows null (z warm-up propagates through three shifts).
    """
    z = _z(pl.col("microprice_dev"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    d3z = d2z - d2z.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((d3z * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zjerk_1p5sig_gate_15s",
    mechanism=(
        "Threshold-gated microprice-pressure JERK: the 15s z-jerk (3rd "
        "difference of z, rate-of-change of acceleration) of "
        "z_300(microprice_dev), weighted by |z|, emitted ONLY when |z|>=1.5 "
        "(two-sided hard gate). The jerk isolates the COMPOUNDING phase of "
        "microprice pressure -- when the price-skew acceleration is itself "
        "accelerating, the quoting urgency has entered a feedback loop. "
        "The 1.5sigma gate ensures this compounding signal fires only when "
        "the microprice-deviation regime is genuinely stretched: in calm "
        "regimes the jerk is tick-level quoting noise with no directional "
        "content. Round-6 established 1.5sigma as the live threshold. "
        "Distinct from the acceleration-gated variant: jerk captures "
        "compounding urgency (d3z~0 when acceleration is steady) that "
        "acceleration alone misses, and the hard gate is a sharper cut "
        "than the soft decay weighting. Hypothesis: the compounding "
        "microprice-pressure phase, when gated to extreme regimes, is the "
        "most selective and highest-IC form of the pressure-signal family."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7D family brief: 1.5sigma two-sided gate applied to the "
        "z-jerk (3rd derivative) on microprice_dev."
    ),
    compute=compute,
)
