"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_x_oir_agree_decay: RECENCY-DECAY variant of the round champion --
the gated emission series z_300(iopv_velocity) x |z_300(oir)| x agree averaged
under a 15s (5-row) linear decay kernel, so only freshly-backed displacement
scores.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
DECAY = 5   # 5 x 3s rows = 15s linear decay kernel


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
    """Decay-weighted champion emission; warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zg = _z(pl.col("oir"), W)
    agree = (zv.sign() == zg.sign()).cast(pl.Float64)
    emission = zv * zg.abs() * agree
    return part.select(_wma(emission, DECAY).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_oir_agree_decay",
    mechanism=(
        "Recency-decayed round champion: the gated emission series "
        "z_300(iopv_velocity) x |z_300(oir)| x agree averaged under a "
        "15s (5-row) linear decay kernel. A flow-backed premium "
        "displacement is continuation-tradeable only while the backing "
        "is FRESH: decayed averaging accumulates confirmation mass over "
        "the last few snapshots while stale confirmations fade, so an "
        "actively-confirmed episode scores and one whose book support "
        "has already lapsed reads near zero. This is a soft temporal "
        "weighting of the R8 champion (the decay itself zeroes no row); "
        "rows where the gate has been off recently naturally collapse "
        "toward zero. Predicts continuation of the emission sign at "
        "15-60s, the horizons where freshness matters most."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R9A family brief direction 9: decay weighting applied "
        "to the round-8 champion premium_vel_x_oir_agree emission "
        "series; kernel idiom from the admitted R6C decay forms."
    ),
    compute=compute,
)
