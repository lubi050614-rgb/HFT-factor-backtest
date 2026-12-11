"""Explore-lane prototype spec (iter-003 R7A, family R7A).

microprice_dev_zaccel_ts_agree: timescale CONFIRMATION gate on the
microprice-deviation z-acceleration. Fast 15s z-acceleration amplified by
slow 60s z-acceleration magnitude, ONLY when both accelerations agree in
direction; zero on disagreement. Weighted by |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("microprice_dev"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on the queue-weighted "
        "fair-value lead: the fast 15s z-acceleration of "
        "z_300(microprice_dev), amplified by the slow 60s z-acceleration "
        "magnitude, emitted ONLY when both accelerations point the same "
        "direction. microprice_dev (micro minus mid, in px) carries the "
        "queue-weighted fair-value lead; its z-acceleration isolates "
        "INTENSIFYING divergence between queue-weighted and quoted "
        "fair value. When BOTH the 15s and 60s curvature agree while the "
        "lead regime is already stretched (high |z|), the multi-horizon "
        "consensus marks a mature acceleration in informed queue "
        "repositioning -- the heavier side is rebuilding at increasing "
        "speed over both seconds and a full minute, dragging mid toward "
        "the microprice at 15-60s. The product form scales with "
        "confirmation STRENGTH on both scales. Disagreement rows are "
        "exactly zero: cross-timescale curvature conflict is treated as "
        "noise. Distinct from microprice_dev_zaccel_extreme_15s (round-6, "
        "single-scale acceleration x |z|): that fires on every nonzero "
        "curvature regardless of multi-horizon confirmation; this fires "
        "only on strict timescale agreement, sparser and more selective."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7A family brief direction 1: extend the zaccel_ts_agree "
        "gate (round-6 winner, oir_zaccel_ts_agree OOS t +22.78) to the "
        "microprice_dev base, which carried the acceleration template "
        "strongly in round 5/6 but has not yet been timescale-gated."
    ),
    compute=compute,
)
