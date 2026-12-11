"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_momentum_60s: sign-persistence (momentum) of the premium velocity
over the trailing 60s -- mean of signed |z|-weighted z_300(iopv_velocity).
A premium that has been drifting one way for a full minute has a program
behind it.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
M = 20   # 20 x 3s rows = 60s momentum window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """Trailing 60s mean of zv * |zv| (signed persistence); warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    return part.select(mom.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_momentum_60s",
    mechanism=(
        "Trailing 60s sign-persistence of premium velocity: the mean of "
        "z_300(iopv_velocity) weighted by its own magnitude (signed-square "
        "average) over the last 20 rows. One-way premium drift sustained "
        "for a full minute is not quote noise -- it flags an active "
        "creation/redemption program or persistent one-sided demand "
        "repricing the ETF against its slow anchor, and AP basket legs "
        "take time to assemble, so a program mid-flight keeps pushing the "
        "displacement. The signed-square form makes extreme persistent "
        "drift dominate while mixed-sign chop cancels toward zero. "
        "Predicts continuation of the momentum sign at 15-300s, decaying "
        "toward 900s as AP capacity catches up; distinct from the "
        "instantaneous agree gates, which condition on concurrent flow "
        "rather than on the velocity's own trailing history."
    ),
    info_set="iopv_velocity",
    inspiration=(
        "iter-003 R9A family brief direction 1: the TIME-STRUCTURE layer "
        "on top of round 8's flow-conditioned premium breakthrough -- "
        "persistence/momentum of the premium velocity itself."
    ),
    compute=compute,
)
