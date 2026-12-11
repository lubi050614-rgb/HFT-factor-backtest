"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_zaccel_1p5sig_gate_15s: HARD TWO-SIDED 1.5sigma gate on the touch
imbalance z-acceleration. The 15s z-acceleration (d2z) of z_300(oir)
emitted ONLY when |z|>=1.5 (both tails), zeroed below the threshold;
weighted by |z| within the gated regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z| * (|z|>=1.5); two-sided gate; warm-up null.

    Rows below 1.5sigma are exactly zeroed; within the gated regime the
    signal scales with |z|.
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((d2z * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zaccel_1p5sig_gate_15s",
    mechanism=(
        "Threshold-gated touch-imbalance acceleration: the 15s z-acceleration "
        "of z_300(oir), weighted by |z|, emitted ONLY when |z|>=1.5 (a "
        "two-sided hard gate -- both tails). Below 1.5sigma the row is "
        "exactly zero: sub-threshold touch regimes are treated as noise. "
        "Round-6's threshold sweep established that 1.5sigma two-sided gates "
        "retain signal (oir/wdi zvel_1p5sig admitted, t~14-16) while 3sigma "
        "is too tight (kills the sample). Distinct from the decay variant "
        "oir_zaccel_extreme_decay_15s (SOFT recency weighting, no row zeroed): "
        "this is a HARD binary cut -- the acceleration of the touch regime "
        "fires only when that regime is genuinely stretched beyond 1.5sigma. "
        "Hypothesis: the intensifying-one-sided-posting signal (d2z) is "
        "predictive only when the touch imbalance is already in an extreme "
        "regime; in calm regimes the same acceleration is just quoting noise "
        "with no directional content."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: 1.5sigma two-sided gate applied to the "
        "z-acceleration on oir; round-6 found 1.5sigma live, 3sigma dead."
    ),
    compute=compute,
)
