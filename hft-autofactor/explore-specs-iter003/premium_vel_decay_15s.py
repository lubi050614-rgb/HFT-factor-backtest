"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_decay_15s: recency-decay-weighted premium velocity -- the
z_300(iopv_velocity) surprise averaged under a 15s (5-row) linear decay
kernel so the freshest displacement dominates.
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
    """Decay-weighted z-velocity; warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    return part.select(_wma(zv, DECAY).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_decay_15s",
    mechanism=(
        "Recency-decayed premium velocity: z_300(iopv_velocity) averaged "
        "under a 15s (5-row) linear decay kernel that weights the newest "
        "snapshot five times the oldest. IOPV velocity mixes genuine "
        "arbitrage pressure with anchor-refresh jumps as the STAR-50 "
        "basket re-quotes; only the FRESH component is tradeable, because "
        "a displacement cause that stopped pushing seconds ago is already "
        "being absorbed by AP creation/redemption. Decay-weighting "
        "therefore isolates still-active pressure from stale drift -- a "
        "soft recency filter (no row zeroed), distinct from the hard "
        "1.5-sigma extreme gate sibling. Predicts continuation of the "
        "decayed velocity sign concentrated at the fastest horizons "
        "(15-60s)."
    ),
    info_set="iopv_velocity",
    inspiration=(
        "iter-003 R9A family brief direction 2: decay weighting as the "
        "time-structure layer on premium velocity; kernel idiom from the "
        "admitted R6C recency-decay forms."
    ),
    compute=compute,
)
