"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_spreadnarrow: premium velocity under CHEAP arbitrage --
z_300(iopv_velocity) emitted ONLY when the quoted spread is unusually TIGHT
(z_300(quoted_spread_ticks) <= -1), exactly zero otherwise.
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
    """z(iopv_velocity) gated by (z_spread <= -1); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zs = _z(pl.col("quoted_spread_ticks"), W)
    gate = (zs <= -1.0).cast(pl.Float64)
    return part.select((zv * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_spreadnarrow",
    mechanism=(
        "Premium velocity under frictionless arbitrage: "
        "z_300(iopv_velocity) emitted ONLY when the quoted spread is "
        "unusually TIGHT (z_300 <= -1). Tight quoting is the low-cost "
        "execution regime: the ETF leg of creation/redemption crosses a "
        "minimal gap, so APs can work premium gaps at near-zero friction "
        "and react within seconds. A premium velocity shock in THIS "
        "regime is therefore arbitrage ELASTIC -- the displacement "
        "immediately pulls opposing AP flow (creation sellers into an "
        "expanding premium, redemption buyers into a compressing one) "
        "that can transact cheaply, so the ETF snaps back AGAINST the "
        "velocity direction. Value carries the velocity sign, predicting "
        "a NEGATIVE RankIC concentrated at 15-60s. This is the mirror "
        "tail of the dead iopv_velz_wide_gate (velocity under WIDE "
        "spread argued shock-trapping and died): the narrow tail has the "
        "opposite economics (fast arbitrage, not trapped arbitrage) and "
        "fires on a disjoint row set. Also distinct from the admitted "
        "iopv_velz_x_spread_z (symmetric product across BOTH spread "
        "tails: this isolates the tight-only regime where the closure "
        "mechanics are clean)."
    ),
    info_set="iopv_velocity, quoted_spread_ticks",
    inspiration=(
        "iter-003 R8-B family brief direction 4: premium dynamics under "
        "the narrow-spread regime -- cheap execution makes premium "
        "velocity shocks revert fast."
    ),
    compute=compute,
)
