"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_zjerk_extreme_decay_15s: RECENCY-DECAY extremeness weighting on the
z-JERK (3rd difference of z) applied to the touch imbalance. The 15s
z-jerk (d3z = d(d2z)) of z_300(oir) weighted by a linearly-decayed |z|
over a trailing 20-row (60s) window.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk
DECAY = 20  # 20-row (60s) linear decay kernel for |z|


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _wma(x: pl.Expr, d: int) -> pl.Expr:
    """Causal linearly-weighted moving average (recent-heavy) over d rows.

    weight[k] = (d - k) for shift k = 0..d-1 (current row gets weight d,
    oldest gets 1). Built arithmetically from shifts -- no ewm_mean
    (polars 1.43 ewm_mean NaN-poisons after leading nulls).
    """
    wt = d * (d + 1) // 2
    terms = [(d - k) * x.shift(k) for k in range(d)]
    num = terms[0]
    for t in terms[1:]:
        num = num + t
    return num / wt


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * decayed_|z| where d3z is the 15s jerk of z; warm-up null.

    The jerk is the 3rd difference (d of d2z): the rate of change of the
    acceleration. Warm-up rows null (z warm-up propagates through three
    shifts).
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    d3z = d2z - d2z.shift(LAG)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select((d3z * decayed_absz).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zjerk_extreme_decay_15s",
    mechanism=(
        "Recency-decayed touch-imbalance JERK: the 15s z-jerk (3rd "
        "difference of z, the rate-of-change of acceleration) of "
        "z_300(oir), weighted by a recently-decayed extremeness (20-row "
        "linear WMA of |z|). The jerk isolates the COMPOUNDING phase of "
        "touch repositioning that even acceleration cannot capture: when "
        "|d3z| is large, the quoting programs are not merely accelerating "
        "their one-sided posting (that is d2z) but ACCELERATING THEIR "
        "ACCELERATION -- the urgency is itself growing, a regime where "
        "queue management is entering a feedback loop (each refresh pulls "
        "or adds faster than the last). A steady acceleration scores ~0 "
        "on jerk (constant d2z -> d3z~0); only acceleration-that-is-"
        "changing fires. Weighting by decayed |z| ensures this compounding "
        "signal only fires when the touch regime has been sustained-"
        "recently extreme, filtering the flicker that dominates "
        "instantaneous |oir|. Hypothesis: the compounding-urgency phase "
        "of a committed-extreme touch regime is a stronger reversal/"
        "continuation signal than the raw acceleration."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the z-jerk "
        "(3rd derivative) on oir; extends the decay-acceleration template "
        "one derivative further."
    ),
    compute=compute,
)
