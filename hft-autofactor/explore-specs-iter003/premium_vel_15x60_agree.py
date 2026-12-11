"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_15x60_agree: two-scale VELOCITY consensus on the premium regime
-- the 15s z-velocity of z_300(iopv_premium) amplified by the 60s z-velocity
magnitude, ONLY when both share sign. Zero on disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG15 = 5   # 5 x 3s rows = 15s lookback
LAG60 = 20  # 20 x 3s rows = 60s lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """dz15 * |dz60| when the two velocities share sign; else 0.

    Warm-up rows null (~120 rows: 300s z window plus the 60s lookback).
    """
    z = _z(pl.col("iopv_premium"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select(
        (dz15 * dz60.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_15x60_agree",
    mechanism=(
        "Two-scale velocity consensus on the premium regime: the fast 15s "
        "z-velocity of z_300(iopv_premium), amplified by the 60s "
        "z-velocity magnitude, emitted ONLY when both velocities share "
        "sign. Agreement means the ETF-vs-NAV gap is moving in the same "
        "direction over BOTH the last 15 seconds and the last minute -- "
        "a persistent, still-active displacement, not a one-snapshot "
        "wobble. Persistent premium drift reads as sustained demand "
        "repricing the ETF relative to a slow anchor (the IOPV tracks "
        "basket quotes that themselves take seconds to re-quote during "
        "fast STAR-50 moves); AP restoration capacity is bounded by "
        "basket assembly, so confirmed displacements CONTINUE at the "
        "margin over 15-60s before closure accumulates toward 300-900s. "
        "Value carries the fast velocity sign (predicted positive RankIC "
        "of its own sign at short horizons). Disagreement rows are "
        "exactly zero. First-derivative sibling of "
        "premium_zaccel_ts_agree (curvature consensus): velocity "
        "consensus asks 'is the displacement sustained', acceleration "
        "consensus asks 'is it intensifying' -- distinct questions on "
        "the same regime. The ts-agreement gate keeps the premium base "
        "conditional per the round-5 lesson that plain premium "
        "z-velocity forms are dead."
    ),
    info_set="iopv_premium",
    inspiration=(
        "iter-003 R8-B family brief direction 5: premium velocity "
        "timescale-confirmation (15s x 60s agreement) on the premium "
        "regime itself."
    ),
    compute=compute,
)
