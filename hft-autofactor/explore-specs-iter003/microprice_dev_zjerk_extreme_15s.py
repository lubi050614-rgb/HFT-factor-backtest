"""Explore-lane prototype spec (iter-003 R7C, family R7C).

microprice_dev_zjerk_extreme_15s: JERK-extremity product on the microprice
deviation. The 3rd difference of z (15s jerk = diff of acceleration),
weighted by level extremity |z|. Extends the admitted jerk_extreme family
(oir/wdi/fullbook_imb/lastgap) to the microprice-pressure base: captures
abrupt curvature breaks in how the trade-weighted touch pressure is pulling
away from the mid.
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
    """d3z * |z| where d3z = 15s jerk of z (diff of the acceleration).

    Warm-up rows null (z warm-up propagates through three shifts).
    """
    z = _z(pl.col("microprice_dev"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    return part.select((d3z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zjerk_extreme_15s",
    mechanism=(
        "Jerk-weighted microprice-pressure stretch: the 15s jerk of "
        "z_300(microprice_dev) -- the 3rd difference, the change rate of "
        "the acceleration -- weighted by |z|. The microprice deviation "
        "(microprice minus mid, pressure-weighted by best-quote sizes) is "
        "the cleanest single number summarizing which side the touch is "
        "actively pulling toward. Its acceleration (d2z) measures whether "
        "that pull is intensifying; its JERK (d3z) measures whether the "
        "intensification just broke -- a sudden snap from accelerating to "
        "decelerating (or vice versa) marks a regime where the synthetic "
        "pressure gradient just changed quoting behavior. Against an "
        "already-stretched microprice regime (high |z|), the abrupt "
        "curvature break is decisive: the pressure regime broke and price "
        "follows the new direction at 15-60s. Steady extreme acceleration "
        "scores ~0 here (constant d2z -> d3z~0); only curvature BREAKS "
        "fire, distinguishing this from the 2nd-derivative zaccel template."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7C family brief: extend jerk_extreme (d3z*|z|, proven on "
        "oir/wdi/fullbook_imb/lastgap in R6) to the microprice_dev base, "
        "which carries pressure-gradient info orthogonal to pure book "
        "imbalance."
    ),
    compute=compute,
)
