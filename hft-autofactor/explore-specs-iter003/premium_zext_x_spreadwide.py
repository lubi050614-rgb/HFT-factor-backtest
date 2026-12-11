"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_zext_x_spreadwide: stress-TRAPPED premium extremes -- premium regime
|z_300(iopv_premium)| >= 1.5 while the quoted spread is unusually WIDE
(z_300(quoted_spread_ticks) >= 1); value points the closure direction.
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
    """-z_prem gated by (|z_prem| >= 1.5) AND (z_spread >= 1); warm-up null."""
    zp = _z(pl.col("iopv_premium"), W)
    zs = _z(pl.col("quoted_spread_ticks"), W)
    gate = ((zp.abs() >= 1.5) & (zs >= 1.0)).cast(pl.Float64)
    return part.select((-zp * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_zext_x_spreadwide",
    mechanism=(
        "Stress-trapped premium extremes: -z_300(iopv_premium) emitted "
        "ONLY when the premium regime is stretched (|z| >= 1.5) AND the "
        "quoted spread is unusually wide (z_300 >= 1). Wide spreads are "
        "the quoting signature of stressed, adverse-selection-filled "
        "markets -- and they are also the execution tax on AP "
        "creation/redemption: the ETF leg of the arbitrage crosses a "
        "wider gap, eating the arb margin. When the premium is extreme "
        "under wide quoting, APs STAND DOWN (the gap is costly to close "
        "right now), the mispricing is TRAPPED, and reversion pressure "
        "accumulates with every snapshot it persists. The eventual "
        "closure is therefore larger and more abrupt than in calm "
        "regimes. Value points the closure direction (-z_prem), "
        "predicting a POSITIVE RankIC concentrated at the LONG horizons "
        "(300/900s) where trapped gaps finally release; the raw premium "
        "level alone is dead (round-2 0/8), so both the extremity gate "
        "and the stress-regime condition are essential. Distinct from "
        "iopv_drift_wide_gate (library: VELOCITY drift under wide spread "
        "-- different derivative, one-sided gate on a different base) and "
        "from prem_reversion_x_rv (dead: soft product with realized-vol z "
        "and no extremity gate)."
    ),
    info_set="iopv_premium, quoted_spread_ticks",
    inspiration=(
        "iter-003 R8-B family brief direction 4: premium extremes under "
        "the wide-spread quoting-stress regime -- creation/redemption "
        "execution cost traps the gap."
    ),
    compute=compute,
)
