"""Explore-lane prototype spec (iter-003 R7C, family R7C).

oir_zsnap_extreme_15s: SNAP-extremity product on oir. The 4th difference
of z (15s snap = diff of jerk, one notch above jerk on the derivative
ladder), weighted by |z|. Tests whether the ladder extends: steady jerk
-> d4z~0; only a change-in-the-change-of-acceleration fires.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk, snap


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d4z * |z| where d4z = 15s snap of z (diff of the jerk).

    Warm-up rows null (z warm-up propagates through four shifts).
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    d4z = d3z - d3z.shift(LAG)   # 15s snap of z (4th derivative)
    return part.select((d4z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zsnap_extreme_15s",
    mechanism=(
        "Snap-weighted touch-regime stretch: the 15s snap of z_300(oir) -- "
        "the 4th difference, the change rate of the jerk -- weighted by "
        "|z|. The snap (d4z) is one derivative above jerk: it fires only "
        "when the JERK ITSELF changes -- a discontinuity in the curvature-"
        "break pattern. Steady jerk (constant d3z) -> d4z~0; steady "
        "acceleration (constant d2z) -> d3z~0 AND d4z~0. So the snap "
        "isolates the rarest, highest-order regime breaks: moments where "
        "the quoting behavior's rate-of-change-of-change-of-change just "
        "shifted. Against a stretched touch regime (high |z|), a snap "
        "marks a meta-regime break -- not just 'the acceleration broke' "
        "(jerk) but 'the pattern of acceleration breaks itself broke.' "
        "This is a sparser, more selective signal than jerk; it tests "
        "whether the derivative ladder extends productively one more "
        "notch. If the snap carries incremental IC beyond jerk, it "
        "implies that market makers exhibit quantized quoting regimes "
        "whose transitions are sharp enough to be detected at the 4th "
        "derivative."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7C family brief: the 4th derivative (snap) tests "
        "whether the ladder that produced velocity -> acceleration -> "
        "jerk extends one more notch. Jerk was live in R6 (t=+15.41); "
        "snap probes whether an even higher-order discontinuity carries "
        "signal."
    ),
    compute=compute,
)
