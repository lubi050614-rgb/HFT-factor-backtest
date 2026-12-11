"""Explore-lane prototype spec (iter-003 R8, family R8A).

ti60_zaccel_ts_agree: timescale CONFIRMATION gate on the taker-imbalance
z-acceleration. Fast 15s z-acceleration of z_300(trade_imbalance_60s)
amplified by the slow 60s z-acceleration magnitude, ONLY when both
accelerations share sign; zero on disagreement.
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
    """d2z15 * |d2z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("trade_imbalance_60s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ti60_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on taker aggression: the "
        "fast 15s z-acceleration of z_300(trade_imbalance_60s), "
        "amplified by the slow 60s z-acceleration magnitude, emitted "
        "ONLY when both accelerations share sign. trade_imbalance_60s "
        "is the signed aggressive-volume balance (Vbuy-Vsell)/(Vbuy+"
        "Vsell) of the trailing minute -- the active-channel direction "
        "gauge. Its z-acceleration isolates INTENSIFYING one-sided "
        "aggression regimes. When BOTH the 15s and 60s curvature agree, "
        "the aggression ramp is multi-horizon: the fastest marketable "
        "flow and the minute-scale taker trend are both steepening in "
        "the same direction -- a sustained sweep program, not a ping-"
        "pong flicker, whose signed direction continues at 15-60s while "
        "resting liquidity depletes. The |z| weight confines firing to "
        "already-stretched taker regimes; disagreement rows are exactly "
        "zero (conflicting curvature = fighting order flow = noise). "
        "Template status: the ts_agree gate was the round-6/7 winner on "
        "book bases (oir t +22.78). On the taker base the single-scale "
        "forms exist (ti60_zaccel_extreme_15s, ti60_zaccel_x_15s -- the "
        "latter IS-dead in round-6, matching the 'x-base form is dead' "
        "lesson); the confirmation-only gate is the untested taker form "
        "and the one the evidence favors."
    ),
    info_set="trade_imbalance_60s",
    inspiration=(
        "iter-003 R8A family brief direction 5: trade-imbalance multi-"
        "window agreement via the timescale-confirmation template -- "
        "the round-6/7 winning gate applied to the taker base, whose x-"
        "form died in round-6."
    ),
    compute=compute,
)
