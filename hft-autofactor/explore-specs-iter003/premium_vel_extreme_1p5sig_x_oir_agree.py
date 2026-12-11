"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_extreme_1p5sig_x_oir_agree: the round champion agree product
restricted to EXTREME premium velocity -- z_300(iopv_velocity) x |z_300(oir)|
under sign agreement, emitted only when |z_velocity| >= 1.5 (two-sided).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
SIG = 1.5   # two-sided extremeness threshold on the velocity z


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |z_oir| * agree * (|zv| >= 1.5); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zg = _z(pl.col("oir"), W)
    agree = (zv.sign() == zg.sign()).cast(pl.Float64)
    gate = (zv.abs() >= SIG).cast(pl.Float64)
    return part.select((zv * zg.abs() * agree * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_extreme_1p5sig_x_oir_agree",
    mechanism=(
        "Extreme flow-backed premium velocity: the round-8 champion "
        "product z_300(iopv_velocity) x |z_300(oir)| under the "
        "sign-agreement gate, further restricted to rows where the "
        "velocity z itself is stretched beyond 1.5 sigma (two-sided). "
        "Rounds 6-7 established that 1.5-sigma two-sided gates stay "
        "live while 3-sigma gates starve the sample; applying the cut "
        "here asks whether the agree gate's continuation economics "
        "concentrate in genuinely extreme velocity regimes -- "
        "program-driven bursts repricing the ETF against a slow anchor "
        "rather than ordinary drift. Gated rows carry the velocity "
        "sign (predicted positive short-horizon RankIC, concentrated at "
        "15-60s); sub-threshold and disagreement rows are exactly zero, "
        "so the sparse tail is isolated cleanly."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R9A family brief direction 8: extremeness under "
        "agreement; threshold calibration from the round-6/7 lesson "
        "(1.5sigma live, 3sigma dead)."
    ),
    compute=compute,
)
