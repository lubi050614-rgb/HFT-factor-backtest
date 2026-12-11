"""Explore-lane prototype spec (iter-003 R7A, family R7A).

depth5_imb_zaccel_ts_agree: timescale CONFIRMATION gate on the flat-
weighted top-5 depth imbalance z-acceleration. Fast 15s z-acceleration
amplified by slow 60s z-acceleration magnitude, ONLY when both
accelerations agree; zero on disagreement. Weighted by |z|.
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


def _depth5_imb() -> pl.Expr:
    """(depth_bid5 - depth_ask5) / (sum); null when denominator is 0."""
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    den = db + da
    return (
        pl.when(den > 0.0)
        .then((db - da) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(_depth5_imb(), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="depth5_imb_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on the visible-stack "
        "imbalance: the fast 15s z-acceleration of z_300(flat-weighted "
        "top-5 depth imbalance), amplified by the slow 60s z-acceleration "
        "magnitude, emitted ONLY when both accelerations agree in "
        "direction. The flat-weighted top-5 ratio (unlike the engine's "
        "exp-weighted wdi) is proportionally more sensitive to level 3-5 "
        "queue fills and pulls -- the outer visible stack where larger "
        "resting orders sit. When BOTH 15s and 60s curvature confirm "
        "while the outer-stack regime is already stretched (high |z|), "
        "the multi-horizon consensus marks a mature acceleration in "
        "outer-stack repositioning: market makers pulling and reposting "
        "outer visible levels at increasing speed over both seconds and "
        "a full minute. The product form scales with confirmation "
        "strength on both scales. Disagreement rows are exactly zero: "
        "cross-timescale curvature conflict in the outer stack is noise. "
        "Distinct from depth5_imb_zaccel_extreme_15s (round-6, single-"
        "scale acceleration x |z|): that fires on any nonzero curvature; "
        "this requires the slow 60s acceleration to confirm, isolating "
        "unambiguous multi-horizon outer-stack intensification."
    ),
    info_set="depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R7A family brief direction 1: extend the zaccel_ts_agree "
        "gate to the flat-weighted top-5 imbalance. The round-4/6 "
        "acceleration products on this base were strong, but the "
        "timescale-confirmation gate has not yet been applied to the "
        "flat-weighted outer stack."
    ),
    compute=compute,
)
