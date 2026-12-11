"""Explore-lane prototype spec (iter-003 R7D, family R7D).

microprice_dev_vel_accel_div_decay_15s: RECENCY-DECAY extremeness weighting
on the velocity-over-acceleration exhaustion ratio applied to microprice
deviation. The ratio z(dz)/(1+|z(d2z)|) of z_300(microprice_dev) weighted by
a linearly-decayed |z| over a trailing 20-row (60s) window.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity and acceleration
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
    """(z(dz)/(1+|z(d2z)|)) * decayed_|z| on microprice_dev; warm-up null."""
    z_e = _z(pl.col("microprice_dev"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"),
        dz_e.alias("_dz"),
        d2z_e.alias("_d2z"),
    )
    tmp = tmp.select(
        pl.col("_z"),
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    decayed_absz = _wma(pl.col("_z").abs(), DECAY)
    ratio = pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())
    return tmp.select((ratio * decayed_absz).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_vel_accel_div_decay_15s",
    mechanism=(
        "Recency-decayed microprice-pressure exhaustion: the velocity-over-"
        "acceleration ratio of z_300(microprice_dev) weighted by a "
        "recently-decayed extremeness (20-row linear WMA of |z|). The "
        "ratio isolates overextension -- the microprice-pressure velocity "
        "(how fast the best-quote-quantity skew is pushing the microprice) "
        "is extreme but its acceleration has faded, so the price-pressure "
        "thrust is running ahead of its curvature fuel. Weighting by "
        "decayed |z| restricts the exhaustion signal to pressure regimes "
        "sustained across 30-60s: exhaustion of a committed microprice "
        "skew (persistent order-imbalance pressure) is a stronger "
        "reversion signal than exhaustion of a single-snapshot quote "
        "perturbation. Distinct from the oir variant: microprice_dev reads "
        "the quantity-implied price skew directly (a price-metric view of "
        "pressure) rather than the raw best-quote qty ratio, so "
        "overextension here is about the price-level implication of "
        "pressure unwinding."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "exhaustion ratio on microprice_dev."
    ),
    compute=compute,
)
