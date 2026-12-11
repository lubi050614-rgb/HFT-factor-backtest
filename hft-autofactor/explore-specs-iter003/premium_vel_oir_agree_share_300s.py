"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_oir_agree_share_300s: REGIME PERSISTENCE of premium-flow
agreement -- share of trailing 300s rows where z_300(iopv_velocity) and
z_300(oir) shared sign, mapped to [-1, 1] and signed by the current premium
velocity. Not instantaneous: the whole-window relationship memory.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window AND share window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * (2 * trailing_share_agree - 1); warm-up rows null.

    Share = trailing-300s fraction of rows where sign(zv) == sign(z_oir);
    warm-up (~200 rows: z window plus the share window) stays null.
    """
    zv = _z(pl.col("iopv_velocity"), W)
    zg = _z(pl.col("oir"), W)
    flag = (zv.sign() == zg.sign()).cast(pl.Float64)
    share = flag.rolling_mean(window_size=W, min_samples=W)
    return part.select((zv * (2.0 * share - 1.0)).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_oir_agree_share_300s",
    mechanism=(
        "Regime persistence of premium-flow agreement: the share of "
        "trailing 300s rows where the z_300(iopv_velocity) and "
        "z_300(oir) signs agreed, stretched to [-1, 1] and signed by "
        "the current velocity z. A persistently-backed premium regime "
        "(high agree share) is a structural displacement -- "
        "creation/redemption pressure and book state aligned for five "
        "minutes straight -- and the current drift CONTINUES; a "
        "persistently-opposed regime (low share) is a chronically "
        "unsupported premium that keeps snapping back, so the current "
        "velocity REVERTS. The symmetric form therefore predicts "
        "continuation under supportive regimes and reversion under "
        "hostile ones, while instantaneous disagreement noise is "
        "averaged out over the whole window. A slow regime signal: "
        "targets 60-900s rather than the fastest horizons."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R9A family brief direction 11: the agree gate lifted "
        "from an instantaneous row-level condition to a trailing-window "
        "regime statistic."
    ),
    compute=compute,
)
