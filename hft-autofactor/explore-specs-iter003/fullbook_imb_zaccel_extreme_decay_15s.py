"""Explore-lane prototype spec (iter-003 R7D, family R7D).

fullbook_imb_zaccel_extreme_decay_15s: RECENCY-DECAY extremeness weighting
on the z-acceleration product applied to the FULL-BOOK imbalance. The 15s
z-acceleration of z_300(fullbook_imb) weighted by a linearly-decayed |z|
over a trailing 20-row (60s) window.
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


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null when denominator is 0."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * decayed_|z| where decayed_|z| = wma(|z|, 20); warm-up null."""
    z = _z(_fullbook_imb(), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select((d2z * decayed_absz).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zaccel_extreme_decay_15s",
    mechanism=(
        "Recency-decayed full-book imbalance acceleration: the 15s "
        "z-acceleration of z_300(fullbook_imb) weighted by a "
        "recently-decayed extremeness (20-row linear WMA of |z|). The "
        "full-book imbalance (total_bid_vol vs total_ask_vol across ALL "
        "levels) captures deeper institutional positioning than the "
        "top-of-book touch, and its z-acceleration (d2z) isolates the "
        "curvature of that depth regime -- whether the whole-book tilt is "
        "INTENSIFYING. Weighting by decayed |z| rather than instantaneous "
        "|z| filters single-snapshot depth spikes (a one-row bulk "
        "add/cancel that inflates instantaneous |z| but does not persist): "
        "only depth regimes that have held their extreme for 30-60s "
        "accumulate decayed weight. Hypothesis: full-book repositioning "
        "acceleration is more predictive when the depth extreme has been "
        "committed recently, because committed depth extremes reflect "
        "standing passive interest rather than fleeting quote management."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "z-acceleration template on fullbook_imb; round-6 found "
        "fullbook_imb_zvel_extreme_decay survived dedup, extending the "
        "decay idiom to acceleration."
    ),
    compute=compute,
)
