"""Explore-lane prototype spec (iter-003 R7A, family R7A).

fullbook_imb_vel_accel_div_ts_agree: timescale CONFIRMATION gate on the
full-book imbalance velocity-over-acceleration EXHAUSTION ratio. The 15s
exhaustion ratio amplified by the 60s exhaustion-ratio magnitude, ONLY when
both ratios agree in sign. Tests multi-horizon overextension in the outer
queue.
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
    """vel_accel_div(15s) * |vel_accel_div(60s)| when signs agree; else 0.

    Each ratio = z(dz) / (1 + |z(d2z)|). Warm-up rows null.
    """
    z = _z(_fullbook_imb(), W)
    dz15 = z - z.shift(LAG15)
    d2z15 = dz15 - dz15.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z60 = dz60 - dz60.shift(LAG60)

    tmp = part.select(
        dz15.alias("_dz15"),
        d2z15.alias("_d2z15"),
        dz60.alias("_dz60"),
        d2z60.alias("_d2z60"),
    )
    tmp = tmp.select(
        (_z(pl.col("_dz15"), W) / (1.0 + _z(pl.col("_d2z15"), W).abs())).alias("_r15"),
        (_z(pl.col("_dz60"), W) / (1.0 + _z(pl.col("_d2z60"), W).abs())).alias("_r60"),
    )
    return tmp.select(
        (
            pl.col("_r15")
            * pl.col("_r60").abs()
            * (pl.col("_r15").sign() == pl.col("_r60").sign()).cast(pl.Float64)
        ).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_vel_accel_div_ts_agree",
    mechanism=(
        "Timescale-confirmation exhaustion on the broad book: the 15s "
        "velocity-over-acceleration exhaustion ratio of z_300(full-book "
        "imbalance), amplified by the 60s exhaustion-ratio magnitude, "
        "emitted ONLY when both ratios share sign. The full-book "
        "imbalance sees passive depth beyond level 5 -- outer-queue "
        "institutional tilt. The exhaustion ratio (z(dz) / (1 + "
        "|z(d2z)|)) is large when the outer-queue rebuild velocity is "
        "extreme but its acceleration has faded -- a broad-book thrust "
        "running ahead of its curvature fuel, characteristic of an "
        "overextended institutional repositioning about to revert. When "
        "the SAME exhaustion signature appears at both 15s and 60s (sign "
        "agreement), the overextension is multi-horizon: both the short- "
        "and long-horizon passive programs are running ahead of their "
        "fuel simultaneously, a stronger and more mature exhaustion "
        "than a single-scale spike. The product form scales with the "
        "depth of multi-horizon confirmation. Disagreement rows are "
        "exactly zero. Distinct from fullbook_imb_zaccel_ts_agree "
        "(round-6, acceleration-confirmation on the broad book): that "
        "captures coordinated intensification; this captures its dual -- "
        "coordinated exhaustion, an event class the acceleration "
        "template cannot see."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7A family brief direction 3: apply the ts_agree gate "
        "to the vel_accel_div exhaustion ratio on the full-book base. "
        "The outer queue carried the strongest single-scale signals in "
        "round-2/3; the multi-horizon exhaustion variant probes whether "
        "coordinated institutional overextension is a distinct reversion "
        "trigger."
    ),
    compute=compute,
)
