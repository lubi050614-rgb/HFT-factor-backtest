"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_ti60_agree: premium velocity gated by AGGRESSOR direction --
z_300(iopv_velocity) weighted by raw |trade_imbalance_60s|, emitted ONLY when
the velocity sign agrees with the 60s taker imbalance sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |ti_60| * (sign(zv) == sign(ti_60)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    t = pl.col("trade_imbalance_60s")
    agree = (zv.sign() == t.sign()).cast(pl.Float64)
    return part.select((zv * t.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ti60_agree",
    mechanism=(
        "Aggressor-backed premium displacement: z_300(iopv_velocity) scaled "
        "by the raw 60s taker imbalance magnitude |trade_imbalance_60s| "
        "(bounded [-1,1], so it is used un-z-scored as a conviction "
        "weight) and emitted ONLY when the two share sign. Marketable "
        "orders are the executed tip of order flow: when aggressors have "
        "been net buying for a full minute while the premium keeps "
        "expanding, the ETF-vs-NAV gap is being widened BY executed "
        "demand, not by a drifting anchor. Creation arbitrage (APs selling "
        "ETF against basket purchases) is the restoring force, but each "
        "creation unit requires basket assembly, so the absorptive supply "
        "arrives with a lag; over 15-60s the aggressive displacement "
        "continues. Value carries the velocity sign, predicting "
        "short-horizon continuation of the ETF move and decay toward the "
        "900s horizon. Disagreement rows are exactly zero. Complements "
        "premium_vel_x_oir_agree / _ofi15_agree (quote-side backing) with "
        "the TRADE-side backing lens; a premium move confirmed by executed "
        "aggression is the highest-conviction displacement of the three."
    ),
    info_set="iopv_velocity, trade_imbalance_60s",
    inspiration=(
        "iter-003 R8-B family brief direction 1: premium velocity gated by "
        "order-flow directional confirmation, using the aggressor "
        "(taker-imbalance) lens."
    ),
    compute=compute,
)
