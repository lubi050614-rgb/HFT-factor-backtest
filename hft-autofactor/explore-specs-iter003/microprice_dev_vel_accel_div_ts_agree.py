"""Explore-lane prototype spec (iter-003 R7A, family R7A).

microprice_dev_vel_accel_div_ts_agree: timescale CONFIRMATION gate on the
microprice-deviation velocity-over-acceleration EXHAUSTION ratio. The 15s
exhaustion ratio amplified by the 60s exhaustion-ratio magnitude, ONLY when
both ratios agree in sign. Tests multi-horizon overextension of the
queue-weighted fair-value lead.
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
    """vel_accel_div(15s) * |vel_accel_div(60s)| when signs agree; else 0.

    Each ratio = z(dz) / (1 + |z(d2z)|). Warm-up rows null.
    """
    z = _z(pl.col("microprice_dev"), W)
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
    name="microprice_dev_vel_accel_div_ts_agree",
    mechanism=(
        "Timescale-confirmation exhaustion on the queue-weighted "
        "fair-value lead: the 15s velocity-over-acceleration exhaustion "
        "ratio of z_300(microprice_dev), amplified by the 60s "
        "exhaustion-ratio magnitude, emitted ONLY when both ratios share "
        "sign. microprice_dev (micro minus mid, in px) carries the "
        "queue-weighted fair-value lead. The exhaustion ratio "
        "(z(dz) / (1 + |z(d2z)|)) is large when the fair-value-lead "
        "velocity is extreme but its acceleration has faded -- the "
        "queue-pressure divergence is running ahead of its curvature "
        "fuel, characteristic of an overextended lead about to revert. "
        "When the SAME exhaustion signature appears at both 15s and 60s "
        "(sign agreement), the overextension is multi-horizon: both the "
        "short- and long-horizon queue-reweighting processes are running "
        "ahead of their fuel simultaneously. The product form scales "
        "with the depth of multi-horizon confirmation. Disagreement rows "
        "are exactly zero. Distinct from microprice_dev_zaccel_ts_agree "
        "(R7A sibling, acceleration-confirmation): that captures "
        "intensifying fair-value-lead divergence; this captures its dual "
        "-- multi-horizon exhaustion of that divergence, a reversion "
        "trigger the acceleration template cannot see."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7A family brief direction 3: apply the ts_agree gate "
        "to the vel_accel_div exhaustion ratio on the microprice_dev "
        "base. The fair-value lead carried strong single-scale "
        "acceleration/velocity signals in rounds 4/5; the multi-horizon "
        "exhaustion variant probes whether coordinated lead-overextension "
        "is a distinct reversion trigger."
    ),
    compute=compute,
)
