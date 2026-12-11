"""Explore-lane prototype spec (iter-003 R7A, family R7A).

ofi_30s_zaccel_ts_agree: timescale CONFIRMATION gate on the ofi_30s
z-acceleration. Fast 15s z-acceleration amplified by slow 60s
z-acceleration magnitude, ONLY when both accelerations agree in direction;
zero on disagreement. Weighted by |z|.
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
    z = _z(pl.col("ofi_30s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_30s_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on the intermediate-window "
        "book flow: the fast 15s z-acceleration of z_300(ofi_30s), "
        "amplified by the slow 60s z-acceleration magnitude, emitted ONLY "
        "when both accelerations agree in direction. ofi_30s averages "
        "order-book-delta flow over half a minute -- a resolution between "
        "burst-level (15s) and minute-norm (60s) where informed passive "
        "programs operate. When BOTH 15s and 60s curvature confirm while "
        "the 30s flow regime is already stretched (high |z|), the "
        "multi-horizon consensus marks a mature acceleration: persistent "
        "flow that was building steadily and is now escalating at "
        "increasing speed over both seconds and a minute, a stronger "
        "commitment than any single-window push. The product form scales "
        "with confirmation strength. Disagreement rows are exactly zero: "
        "cross-timescale flow conflict is noise. Distinct from "
        "ofi_30s_zaccel_extreme_15s (round-6, single-scale acceleration x "
        "|z|): that fires on any nonzero curvature; this requires the "
        "slow 60s acceleration to confirm the 15s one, isolating "
        "unambiguous multi-horizon intensification."
    ),
    info_set="ofi_30s (batch-2 wishlist)",
    inspiration=(
        "iter-003 R7A family brief direction 1: extend the zaccel_ts_agree "
        "gate to the ofi_30s base. The 30s window isolates the "
        "multi-snapshot persistence scale where informed flow programs "
        "operate, and the timescale-confirmation gate is the natural "
        "upgrade over the single-scale _extreme variant."
    ),
    compute=compute,
)
