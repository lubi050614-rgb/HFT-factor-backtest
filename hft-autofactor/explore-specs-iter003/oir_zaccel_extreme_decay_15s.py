"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_zaccel_extreme_decay_15s: RECENCY-DECAY extremeness weighting on the
z-acceleration product applied to the touch imbalance. The 15s z-acceleration
(2nd difference of z) of z_300(oir) weighted by a linearly-decayed |z| over a
trailing 20-row (60s) window: recent sustained-extreme touch regimes dominate
the weight, so acceleration is amplified when the best-quote imbalance has
been COMMITTED-recently extreme, not merely flashed.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity and acceleration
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
    """d2z * decayed_|z| where decayed_|z| = wma(|z|, 20); warm-up null.

    The 20-row linear decay kernel emphasizes recent |z| values: a
    sustained-recent extreme touch-imbalance regime amplifies the
    acceleration more than a single-row flash spike.
    """
    z = _z(pl.col("oir"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select((d2z * decayed_absz).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_zaccel_extreme_decay_15s",
    mechanism=(
        "Recency-decayed touch-imbalance acceleration: the 15s z-acceleration "
        "of z_300(oir) weighted by a RECENTLY-DECAYED extremeness -- a 20-row "
        "(60s) linearly-weighted moving average of |z| (current row weight "
        "20, oldest weight 1). The touch imbalance (oir, best-quote quantity "
        "ratio) is the most flicker-prone book signal -- it changes on every "
        "single order placement or cancellation at the best price, so the "
        "instantaneous |z| used by oir_zaccel_extreme_15s may be dominated by "
        "a transient quote flash rather than committed positioning. The "
        "z-acceleration (d2z) isolates INTENSIFYING one-sided posting (the "
        "curvature of the regime's z-trajectory); weighting it by decayed |z| "
        "ensures the acceleration signal only fires when the touch regime "
        "has held its extreme for 30-60s of snapshots -- genuine positioning "
        "rather than a momentary refresh. Hypothesis: acceleration-driven "
        "touch repositioning is more predictive when amplified by a "
        "COMMITTED-recent extreme than by the instantaneous |z|."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: recency-decay variant of the proven "
        "z-acceleration-extremity product on the touch imbalance; round-6 "
        "established that decay-weighting survived dedup while plain "
        "velocity-extreme got killed 3x."
    ),
    compute=compute,
)
