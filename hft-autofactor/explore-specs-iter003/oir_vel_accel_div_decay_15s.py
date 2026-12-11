"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_vel_accel_div_decay_15s: RECENCY-DECAY extremeness weighting on the
velocity-over-acceleration exhaustion ratio applied to the touch imbalance.
The exhaustion ratio z(dz)/(1+|z(d2z)|) weighted by a linearly-decayed |z|
over a trailing 20-row (60s) window.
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
    """(z(dz)/(1+|z(d2z)|)) * decayed_|z|; warm-up null.

    The ratio is large when touch velocity is extreme but acceleration
    has faded (overextended); weighting by decayed |z| restricts the
    overextension signal to sustained-recent extreme touch regimes.
    """
    z_e = _z(pl.col("oir"), W)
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
    name="oir_vel_accel_div_decay_15s",
    mechanism=(
        "Recency-decayed touch-imbalance exhaustion: the velocity-over-"
        "acceleration ratio z(dz)/(1+|z(d2z)|) of z_300(oir) weighted by "
        "a recently-decayed extremeness (20-row linear WMA of |z|). The "
        "ratio is large when the touch-rebuild velocity is extreme but its "
        "acceleration has faded toward zero -- a thrust running ahead of "
        "its curvature fuel, characteristic of an overextended move about "
        "to exhaust and revert; when acceleration still backs the velocity "
        "the denominator grows and shrinks the ratio. Weighting by decayed "
        "|z| (rather than the instantaneous |z| of the bare oir_vel_accel_div) "
        "restricts the exhaustion signal to touch regimes that have held "
        "their extreme across 30-60s of snapshots: overextension of a "
        "committed-extreme regime (persistent one-sided touch positioning) "
        "is economically different from overextension of a flash spike "
        "(which may simply revert mechanically). Hypothesis: the exhaustion "
        "ratio predicts short-horizon mean-reversion most strongly when the "
        "regime it is exhausting FROM has been sustained-recently extreme."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "exhaustion ratio on oir; round-6 established decay-weighting "
        "survives dedup."
    ),
    compute=compute,
)
