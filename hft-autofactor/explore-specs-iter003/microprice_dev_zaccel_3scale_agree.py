"""Explore-lane prototype spec (iter-003 R7A, family R7A).

microprice_dev_zaccel_3scale_agree: 3-SCALE CONSENSUS gate on the
microprice-deviation z-acceleration. Fire the 15s z-acceleration amplified
by BOTH the 60s and 300s z-acceleration magnitudes, ONLY when all three
share sign. Zero on any disagreement.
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
    z = _z(pl.col("microprice_dev"), W)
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
    name="microprice_dev_zaccel_3scale_agree",
    mechanism=(
        "Three-scale consensus acceleration on the queue-weighted "
        "fair-value lead: the fast 15s z-acceleration of "
        "z_300(microprice_dev), amplified by BOTH the 60s and 300s "
        "z-acceleration magnitudes, emitted ONLY when all three "
        "accelerations share sign. microprice_dev (micro minus mid, in "
        "px) carries the queue-weighted fair-value lead. Its curvature "
        "isolates INTENSIFYING divergence between queue-weighted and "
        "quoted fair value. When the curvature agrees in direction "
        "across 15s, 60s, AND 300s, the divergence is unambiguously "
        "multi-horizon: the fastest quoting programs, medium-horizon "
        "market makers, and slow institutional allocators are ALL "
        "reweighting the queue in the same direction at increasing "
        "speed -- a deeply coordinated fair-value-lead drift that "
        "drags mid toward the microprice at 15-60s. Three-scale "
        "consensus is far harder to fake than two-scale; the surviving "
        "rows are the highest-confidence multi-horizon queue-"
        "reweighting events. The product form scales with confirmation "
        "magnitude on BOTH slow scales. Disagreement on any pair is "
        "exactly zero. Distinct from microprice_dev_zaccel_ts_agree "
        "(R7A sibling, 2-scale): the 3-scale gate is strictly sparser; "
        "adding the 300s anchor filters out 2-scale events that the "
        "slow allocator layer does not corroborate."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7A family brief direction 4: extend the ts_agree gate "
        "from 2-scale to 3-scale consensus on the microprice_dev base. "
        "The fair-value lead is the cleanest summary of queue pressure; "
        "requiring 300s corroboration tests whether slow allocator "
        "agreement identifies the highest-confidence lead-divergence "
        "events."
    ),
    compute=compute,
)
