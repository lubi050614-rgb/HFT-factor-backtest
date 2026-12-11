"""Explore-lane prototype spec (iter-003 R8, family R8A).

ti60_zvel_ts_agree: timescale CONFIRMATION gate on the taker-imbalance
z-VELOCITY (1st derivative). Fast 15s z-velocity of z_300(trade_imbalance_
60s) amplified by slow 60s z-velocity magnitude, ONLY when both velocities
agree in sign; zero on disagreement. Coordinated multi-horizon aggression.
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
    """dz15 * |dz60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("trade_imbalance_60s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    agree = (dz15.sign() == dz60.sign()).cast(pl.Float64)
    return part.select((dz15 * dz60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ti60_zvel_ts_agree",
    mechanism=(
        "Timescale-confirmation velocity on taker aggression: the fast "
        "15s z-velocity of z_300(trade_imbalance_60s), amplified by the "
        "slow 60s z-velocity magnitude, emitted ONLY when both "
        "velocities point the same direction. Velocity (first "
        "derivative) of the taker regime measures the SPEED at which "
        "signed aggressive balance is rebuilding. Agreement between the "
        "15s and 60s velocities means takers are sustaining one-sided "
        "aggression at compatible speeds across both horizons -- a "
        "coordinated marketable program working through the book, not a "
        "single-scale flicker. The product scales with confirmation "
        "STRENGTH on the slow leg; the |z| weight confines firing to "
        "stretched taker regimes. Disagreement rows are exactly zero. "
        "Distinct economic object from its acceleration twin "
        "(ti60_zaccel_ts_agree): velocity isolates COORDINATED regimes "
        "(matched aggression direction at both scales), acceleration "
        "isolates INTENSIFYING regimes (changing aggression speed) -- a "
        "regime can be coordinated without intensifying (steady sweep) "
        "or intensifying without coordinating (one scale speeding while "
        "the other slows). Also distinct from library ti_concord_15_60 "
        "(raw 15s-vs-60s window min-form persistence, rho 0.846 vs "
        "panel): this operates on the z-REGIME derivatives of the 60s "
        "column across LAGS, not on raw window levels."
    ),
    info_set="trade_imbalance_60s",
    inspiration=(
        "iter-003 R8A family brief direction 5: trade-imbalance multi-"
        "window agreement via the ts_agree gate at the first-derivative "
        "level -- the round-7 velocity dual of the winning acceleration "
        "template, applied to the taker base."
    ),
    compute=compute,
)
