"""Explore-lane prototype spec (iter-003 R7A, family R7A).

oir_vel_accel_div_ts_agree: timescale CONFIRMATION gate on the oir
velocity-over-acceleration EXHAUSTION ratio. The 15s exhaustion ratio
(z(dz15) / (1 + |z(d2z15)|)) amplified by the 60s exhaustion-ratio
magnitude, ONLY when both ratios agree in sign. Tests whether multi-horizon
overextension is a stronger reversion signal than single-scale.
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

    Each ratio = z(dz) / (1 + |z(d2z)|); large when velocity is extreme but
    acceleration has faded (overextended), shrunk when acceleration still
    backs velocity (still fueled). Warm-up rows null.
    """
    z = _z(pl.col("oir"), W)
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
    name="oir_vel_accel_div_ts_agree",
    mechanism=(
        "Timescale-confirmation exhaustion on the touch imbalance: the "
        "15s velocity-over-acceleration exhaustion ratio of oir, "
        "amplified by the 60s exhaustion-ratio magnitude, emitted ONLY "
        "when both ratios share sign. The exhaustion ratio "
        "(z(dz) / (1 + |z(d2z)|)) is large when the 15s rebuild velocity "
        "is extreme but its acceleration has faded -- a thrust running "
        "ahead of its curvature fuel, characteristic of an overextended "
        "move about to revert. When the SAME exhaustion signature is "
        "present at both 15s and 60s (sign agreement), the overextension "
        "is multi-horizon: both the short and long quoting processes are "
        "running ahead of their fuel simultaneously, a stronger and more "
        "mature exhaustion than a single-scale flicker. The product "
        "(fast x |slow|) scales with the depth of multi-horizon "
        "confirmation. Disagreement rows are exactly zero: conflicting "
        "exhaustion across timescales is treated as noise. Distinct from "
        "oir_vel_accel_div_15s (round-6, single-scale): that fires on "
        "any 15s overextension regardless of slow-scale corroboration; "
        "this fires only when the exhaustion is unambiguously multi-"
        "horizon, isolating mature regime tops/bottoms. Distinct from "
        "oir_zaccel_ts_agree (acceleration-confirmation): that captures "
        "intensification; this captures its dual -- exhaustion."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7A family brief direction 3: apply the ts_agree gate "
        "to the vel_accel_div exhaustion ratio (round-6 admitted "
        "oir_vel_accel_div_15s). The exhaustion template and the "
        "acceleration template are duals; both deserve the "
        "multi-horizon confirmation upgrade."
    ),
    compute=compute,
)
