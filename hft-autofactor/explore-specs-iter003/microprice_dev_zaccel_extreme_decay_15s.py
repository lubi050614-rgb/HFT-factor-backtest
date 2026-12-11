"""Explore-lane prototype spec (iter-003 R7D, family R7D).

microprice_dev_zaccel_extreme_decay_15s: RECENCY-DECAY extremeness weighting
on the z-acceleration product applied to microprice deviation. The 15s
z-acceleration of z_300(microprice_dev) weighted by a linearly-decayed |z|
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


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * decayed_|z| where decayed_|z| = wma(|z|, 20); warm-up null."""
    z = _z(pl.col("microprice_dev"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select((d2z * decayed_absz).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zaccel_extreme_decay_15s",
    mechanism=(
        "Recency-decayed microprice-pressure acceleration: the 15s "
        "z-acceleration of z_300(microprice_dev) weighted by a "
        "recently-decayed extremeness (20-row linear WMA of |z|). "
        "microprice_dev (microprice minus mid, in price units) measures "
        "the price-pressure skew implied by the best-quote quantities -- "
        "when the bid-side qty dominates, microprice sits above mid and "
        "vice versa. Its z-acceleration (d2z) isolates whether that "
        "pressure skew regime is INTENSIFYING (curvature growing) vs "
        "steady-state. Weighting by decayed |z| filters single-snapshot "
        "quote-spread perturbations that briefly inflate instantaneous "
        "|microprice_dev|: only pressure regimes sustained across 30-60s "
        "of snapshots accumulate decayed weight. Hypothesis: microprice "
        "pressure acceleration predicts short-horizon returns most "
        "strongly when the skew extreme has been committed recently, "
        "because a sustained microprice skew reflects persistent order "
        "imbalance rather than a transient tick-level quote refresh."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "z-acceleration template on microprice_dev."
    ),
    compute=compute,
)
