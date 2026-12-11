"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_zaccel_ts_agree_decay_15s: RECENCY-DECAY weighted timescale-confirmation
acceleration on the touch imbalance. Fast 15s and slow 60s z-acceleration of
oir must agree in sign; the product weighted by a linearly-decayed |z| (20-row
WMA) instead of the instantaneous |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5  # 15s
LAG60 = 20  # 60s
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
    """d2z15 * |d2z60| * decayed_|z| * sign-agree; warm-up null.

    Replaces the instantaneous |z| of oir_zaccel_ts_agree with a
    recency-decayed |z| (20-row linear WMA).
    """
    z = _z(pl.col("oir"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select(
        (d2z15 * d2z60.abs() * decayed_absz * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_zaccel_ts_agree_decay_15s",
    mechanism=(
        "Recency-decayed timescale-confirmation acceleration on touch "
        "imbalance: the fast 15s z-acceleration of z_300(oir) amplified by "
        "the slow 60s z-acceleration magnitude, emitted ONLY when both "
        "accelerations agree in sign, and weighted by a RECENTLY-DECAYED "
        "extremeness (20-row linear WMA of |z|) rather than the "
        "instantaneous |z| of the parent oir_zaccel_ts_agree. Round-6 "
        "established that decay-weighting (recency-committed |z|) survives "
        "dedup while instantaneous |z| weighting is more flicker-prone. "
        "Applied here: the multi-timescale acceleration confirmation "
        "(institutional quoting programs committing at increasing speed "
        "over both seconds and a full minute) fires most strongly when the "
        "touch regime has been sustained-recently extreme -- a confirmed "
        "acceleration of a flash-spike regime carries less information "
        "than a confirmed acceleration of a regime that has held its "
        "extreme for 30-60s. Hypothesis: the decay filter sharpens the "
        "ts_agree confirmation by removing flicker-confirmed events."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "ts_agree gate on oir; round-6's oir_zaccel_ts_agree was the "
        "all-horizon strongest (t+22.78)."
    ),
    compute=compute,
)
