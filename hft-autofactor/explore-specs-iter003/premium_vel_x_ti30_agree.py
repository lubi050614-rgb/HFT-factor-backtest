"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_x_ti30_agree: premium velocity gated by MID-SPEED AGGRESSOR
direction -- z_300(iopv_velocity) weighted by raw |trade_imbalance_30s|,
emitted ONLY when the velocity sign agrees with the 30s taker imbalance
sign. Zero on disagreement.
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
    """zv * |ti_30| * (sign(zv) == sign(ti_30)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    t = pl.col("trade_imbalance_30s")
    agree = (zv.sign() == t.sign()).cast(pl.Float64)
    return part.select((zv * t.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ti30_agree",
    mechanism=(
        "Mid-speed aggressor-backed premium displacement: "
        "z_300(iopv_velocity) scaled by the raw 30s taker imbalance "
        "magnitude |trade_imbalance_30s| (bounded [-1,1], used "
        "un-z-scored as a conviction weight) and emitted ONLY when the "
        "two share sign. A 30s taker imbalance aggregates executed "
        "marketable orders over a full quoting cycle: agreement means "
        "takers have been PERSISTENTLY transacting the ETF in the "
        "premium direction, not a single burst, and such executed "
        "demand keeps repricing the ETF ahead of its lagging anchor "
        "until AP supply arrives with the basket leg. Value carries "
        "the velocity sign (predicted positive RankIC at 15-60s); "
        "disagreement rows are exactly zero. Extends the admitted ti15 "
        "gate (+0.054) to the 30s aggressor lens; the 60s lens died of "
        "OOS collapse in round 8, so 30s probes the boundary of the "
        "useful aggressor bandwidth."
    ),
    info_set="iopv_velocity, trade_imbalance_30s",
    inspiration=(
        "iter-003 R9A family brief direction 13: complete the "
        "aggressor-speed sweep of the agree gate (ti15 admitted weakly, "
        "ti60 dead; ti30 untested)."
    ),
    compute=compute,
)
