"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_ti15_agree: premium velocity gated by FAST AGGRESSOR direction
-- z_300(iopv_velocity) weighted by raw |trade_imbalance_15s|, emitted ONLY
when the velocity sign agrees with the 15s taker imbalance sign.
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
    """zv * |ti_15| * (sign(zv) == sign(ti_15)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    t = pl.col("trade_imbalance_15s")
    agree = (zv.sign() == t.sign()).cast(pl.Float64)
    return part.select((zv * t.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ti15_agree",
    mechanism=(
        "Fast-aggressor-backed premium displacement: "
        "z_300(iopv_velocity) scaled by the raw 15s taker imbalance "
        "magnitude |trade_imbalance_15s| (bounded [-1,1], used "
        "un-z-scored as a conviction weight) and emitted ONLY when the "
        "two share sign. Marketable orders are the executed, "
        "unambiguously-aggressive layer of flow; agreement over the LAST "
        "15 SECONDS means takers are actively transacting the ETF in the "
        "very direction the premium is moving -- informed aggression "
        "repricing the ETF ahead of its anchor (the IOPV lags while the "
        "STAR-50 basket is still being re-quoted). Executed demand of "
        "this freshness is not instantly absorbable: AP creation supply "
        "needs the basket leg, so the displacement CONTINUES over "
        "15-30s. Value carries the velocity sign (predicted positive "
        "RankIC at 15/30s, decaying by 300s). Disagreement rows are "
        "exactly zero. Complements premium_vel_x_ti60_agree (the slow "
        "60s aggressor lens): the 15s gate selects the freshest taker "
        "episodes and should concentrate signal at the shortest "
        "horizons."
    ),
    info_set="iopv_velocity, trade_imbalance_15s",
    inspiration=(
        "iter-003 R8-B family brief directions 1+5: premium velocity "
        "times trade-imbalance concordance at the fast 15s aggressor "
        "horizon."
    ),
    compute=compute,
)
