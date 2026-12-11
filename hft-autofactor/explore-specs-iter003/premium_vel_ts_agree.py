"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_ts_agree: TIMESCALE-CONFIRMATION on the premium velocity column
itself -- the instantaneous iopv_velocity surprise amplified by the 300s
velocity-drift surprise, ONLY when both share sign. Zero on disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window (and drift window)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z(vel) * |z(drift300)| when signs agree; else 0.

    Warm-up rows null (drift needs 100 rows, its z another 100 -> ~200).
    """
    v = pl.col("iopv_velocity")
    zv = _z(v, W)
    zd = _z(v.rolling_mean(window_size=W, min_samples=W), W)
    agree = (zv.sign() == zd.sign()).cast(pl.Float64)
    return part.select((zv * zd.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_ts_agree",
    mechanism=(
        "Two-scale velocity consensus on the premium gap: the "
        "instantaneous velocity surprise z_300(iopv_velocity) amplified by "
        "the slow drift surprise z_300(rolling_mean(iopv_velocity, 300s)), "
        "emitted ONLY when the two share sign. The fast leg asks 'is the "
        "premium moving unusually fast RIGHT NOW'; the slow leg asks 'has "
        "the premium kept drifting in this direction for five minutes'. "
        "Agreement is a sustained arbitrage-pressure trend that is ALSO "
        "freshly accelerating -- an AP creation/redemption program in "
        "active cruise, or a persistent displacement that the anchor has "
        "not absorbed. Such confirmed trends continue at the margin: the "
        "ETF displacement carried by the velocity sign persists over "
        "15-300s before bounded AP capacity closes the gap (decay toward "
        "900s), so the value predicts a RankIC of its own sign at the "
        "short horizons. Disagreement rows are exactly zero. Distinct "
        "from the admitted library legs iopv_vel_z_300s (fast surprise "
        "alone) and iopv_vel_drift_300s (raw slow mean, unconditional): "
        "this is their confirmed INTERSECTION, magnitude-weighted, and "
        "sparse by construction."
    ),
    info_set="iopv_velocity",
    inspiration=(
        "iter-003 R8-B family brief direction 5: premium velocity "
        "timescale-confirmation, combining the two admitted iopv velocity "
        "library legs under a sign-agreement gate."
    ),
    compute=compute,
)
