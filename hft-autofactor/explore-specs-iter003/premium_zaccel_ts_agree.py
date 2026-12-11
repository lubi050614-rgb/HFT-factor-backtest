"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_zaccel_ts_agree: TIMESCALE-CONFIRMATION gate on the premium
z-acceleration -- fast 15s z-acceleration of z_300(iopv_premium) amplified
by the slow 60s z-acceleration magnitude, ONLY when both share sign. Zero on
disagreement.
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
    """d2z15 * |d2z60| when the two accelerations share sign; else 0.

    Warm-up rows null (the 60s acceleration of a 300s z needs ~140 rows).
    """
    z = _z(pl.col("iopv_premium"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select(
        (d2z15 * d2z60.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="premium_zaccel_ts_agree",
    mechanism=(
        "Two-scale consensus premium acceleration: the fast 15s "
        "z-acceleration of z_300(iopv_premium), amplified by the 60s "
        "z-acceleration magnitude, emitted ONLY when both accelerations "
        "share sign. Premium acceleration means the ETF-vs-NAV gap is "
        "ITSELF speeding up -- the displacement is outrunning the AP "
        "restoration machinery (creation/redemption capacity is bounded "
        "by basket execution). When the curvature agrees across 15s AND "
        "60s, the intensification is multi-horizon: both the fast "
        "displacement layer and the slower arbitrage-response layer "
        "register the same ramp. Confirmed acceleration marks premium "
        "moves that CONTINUE at the margin before closure capacity "
        "arrives, so the value (carrying the acceleration sign) predicts "
        "short-horizon continuation of the ETF displacement and decay "
        "toward 900s. Disagreement rows are exactly zero. The ts_agree "
        "gate is the conditional form that round-6 proved revives "
        "otherwise-dead z-derivative templates (oir_zaccel_ts_agree was "
        "the round-6 strongest admission); round-5 killed the PLAIN "
        "premium z-velocity forms, so the premium base is only viable "
        "under such a gate -- this spec applies the winning gate to the "
        "premium side for the first time."
    ),
    info_set="iopv_premium",
    inspiration=(
        "iter-003 R8-B family brief directions 3+5: premium acceleration "
        "in timescale-confirmation form, transplanting the round-6/7 "
        "ts_agree template onto the premium regime base."
    ),
    compute=compute,
)
