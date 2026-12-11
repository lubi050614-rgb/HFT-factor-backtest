"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_3scale_agree: three-scale VELOCITY consensus on the premium
regime -- the 15s z-velocity of z_300(iopv_premium) amplified by BOTH the
60s and 300s z-velocity magnitudes, ONLY when all three share sign. Zero on
any disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s lookback
LAG60 = 20   # 20 x 3s rows = 60s lookback
LAG300 = 100  # 100 x 3s rows = 300s lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """dz15 * |dz60| * |dz300| when all three signs agree; else 0.

    Warm-up rows null (the 300s velocity needs ~200 rows: 300s z window
    plus the 300s lookback; nulls propagate through the sign match).
    """
    z = _z(pl.col("iopv_premium"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    dz300 = z - z.shift(LAG300)
    s15 = dz15.sign()
    s60 = dz60.sign()
    s300 = dz300.sign()
    agree3 = ((s15 == s60) & (s60 == s300)).cast(pl.Float64)
    return part.select(
        (dz15 * dz60.abs() * dz300.abs() * agree3).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_3scale_agree",
    mechanism=(
        "Three-scale velocity consensus on the premium regime: the fast "
        "15s z-velocity of z_300(iopv_premium), amplified by BOTH the 60s "
        "and 300s z-velocity magnitudes, emitted ONLY when all three "
        "share sign. When the ETF-vs-NAV gap has been moving the same way "
        "over seconds, a minute, AND five minutes, the displacement is "
        "multi-horizon persistent -- fast demand, medium-horizon anchor "
        "lag, and slow program flow all aligned -- which is far harder to "
        "fake than two-scale agreement; a single noisy scale breaks the "
        "chain. Round 7 showed 3-scale consensus beats 2-scale on book "
        "imbalances; this extends the admitted 2-scale "
        "premium_vel_15x60_agree with the 300s anchor, isolating only "
        "the deepest consensus events. Predicts continuation of the "
        "velocity sign (positive RankIC of its own sign at short "
        "horizons); disagreement on any pair is exactly zero."
    ),
    info_set="iopv_premium",
    inspiration=(
        "iter-003 R9A family brief direction 3: multi-scale confirmation "
        "on premium velocity; round 7 established 3-scale consensus as "
        "sharper than the 2-scale ts_agree gate."
    ),
    compute=compute,
)
