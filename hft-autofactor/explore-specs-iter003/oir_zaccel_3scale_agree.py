"""Explore-lane prototype spec (iter-003 R7A, family R7A).

oir_zaccel_3scale_agree: 3-SCALE CONSENSUS gate on the oir z-acceleration.
Fire the 15s z-acceleration amplified by BOTH the 60s and 300s
z-acceleration magnitudes, ONLY when all three accelerations share sign
(strict 15s x 60s x 300s consensus). Zero on any disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20
LAG300 = 100


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * |d2z300| when all three signs agree; else 0.

    Warm-up rows null (the 300s acceleration needs ~600 rows = ~30 min of
    warm-up after the 300s z window; nulls propagate through the sign match).
    """
    z = _z(pl.col("oir"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    dz300 = z - z.shift(LAG300)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    d2z300 = dz300 - dz300.shift(LAG300)
    s15 = d2z15.sign()
    s60 = d2z60.sign()
    s300 = d2z300.sign()
    agree3 = ((s15 == s60) & (s60 == s300)).cast(pl.Float64)
    return part.select(
        (d2z15 * d2z60.abs() * d2z300.abs() * agree3).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_zaccel_3scale_agree",
    mechanism=(
        "Three-scale consensus acceleration on the touch imbalance: the "
        "fast 15s z-acceleration of z_300(oir), amplified by BOTH the "
        "60s and 300s z-acceleration magnitudes, emitted ONLY when all "
        "three accelerations share sign. The top-of-book imbalance "
        "regime is the most actively managed quote slot; its curvature "
        "isolates INTENSIFYING one-sided posting. When the curvature "
        "agrees in direction across seconds (15s), a minute (60s), AND "
        "five minutes (300s), the intensification is unambiguously "
        "multi-horizon: the fastest quoting programs, the medium-"
        "horizon market makers, and the slow institutional allocators "
        "are ALL rebuilding the touch in the same direction at "
        "increasing speed. Three-scale consensus is far harder to fake "
        "than two-scale: a single noisy scale breaks the chain, so the "
        "surviving rows are the highest-confidence intensification "
        "events. The product form scales with the magnitude of "
        "confirmation on BOTH slow scales. Disagreement on any pair is "
        "exactly zero. Distinct from oir_zaccel_ts_agree (round-6, "
        "2-scale 15s x 60s): the 3-scale gate is strictly sparser and "
        "more selective; adding the 300s anchor filters out 2-scale "
        "events that the slow allocator layer does not corroborate, "
        "isolating only the deepest multi-horizon consensus."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7A family brief direction 4: extend the ts_agree gate "
        "from 2-scale (15s x 60s) to 3-scale (15s x 60s x 300s) "
        "consensus. The 2-scale gate was the round-6 winner; the "
        "3-scale variant tests whether adding the five-minute anchor "
        "sharpened selectivity further isolates the strongest "
        "intensification events."
    ),
    compute=compute,
)
