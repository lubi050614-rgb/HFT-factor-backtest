"""Explore-lane prototype spec (iter-003 R7A, family R7A).

fullbook_imb_zaccel_3scale_agree: 3-SCALE CONSENSUS gate on the full-book
imbalance z-acceleration. Fire the 15s z-acceleration amplified by BOTH
the 60s and 300s z-acceleration magnitudes, ONLY when all three share sign.
Zero on any disagreement.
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
    """d2z15 * |d2z60| * |d2z300| when all three signs agree; else 0.

    Warm-up rows null (the 300s acceleration needs ~600 rows = ~30 min of
    warm-up after the 300s z window; nulls propagate through the sign match).
    """
    z = _z(_fullbook_imb(), W)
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
    name="fullbook_imb_zaccel_3scale_agree",
    mechanism=(
        "Three-scale consensus acceleration on the broad book: the fast "
        "15s z-acceleration of z_300(full-book imbalance), amplified by "
        "BOTH the 60s and 300s z-acceleration magnitudes, emitted ONLY "
        "when all three accelerations share sign. The full-book "
        "imbalance sees passive depth beyond level 5 -- outer-queue "
        "institutional tilt. Its curvature isolates INTENSIFYING outer-"
        "queue repositioning. When the curvature agrees in direction "
        "across 15s, 60s, AND 300s, the intensification is "
        "unambiguously multi-horizon across the full institutional "
        "spectrum: fast market makers, medium-horizon passive programs, "
        "and slow allocators are ALL rebuilding the outer queue in the "
        "same direction at increasing speed. Three-scale consensus on "
        "institutional outer-queue flow is far harder to fake than "
        "two-scale -- a single noisy scale breaks the chain. The "
        "product form scales with confirmation magnitude on BOTH slow "
        "scales. Disagreement on any pair is exactly zero. Distinct "
        "from fullbook_imb_zaccel_ts_agree (round-6, 2-scale): the "
        "3-scale gate is strictly sparser; adding the 300s anchor "
        "filters out 2-scale events that the slow allocator layer does "
        "not corroborate, isolating only the deepest multi-horizon "
        "outer-queue consensus."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7A family brief direction 4: extend the ts_agree gate "
        "from 2-scale to 3-scale consensus on the full-book base. The "
        "outer-queue substrate is where the largest passive positions "
        "sit; requiring 300s corroboration tests whether slow allocator "
        "agreement identifies the highest-impact broad-book "
        "intensification events."
    ),
    compute=compute,
)
