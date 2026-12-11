"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_ofi15_agree: premium velocity gated by FAST book-delta flow
direction -- z_300(iopv_velocity) weighted by |z_300(ofi_15s)|, emitted ONLY
when the two share sign (directional confirmation at the 15s flow horizon).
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
    """zv * |z_ofi15| * (sign(zv) == sign(z_ofi15)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (zv.sign() == zf.sign()).cast(pl.Float64)
    return part.select((zv * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ofi15_agree",
    mechanism=(
        "Fast-flow-backed premium displacement: z_300(iopv_velocity) scaled "
        "by |z_300(ofi_15s)| and emitted ONLY when the two share sign. "
        "ofi_15s aggregates order-book-delta flow over the last 15 seconds "
        "-- the footprint of aggressive programs actively rebuilding the "
        "book. When the premium velocity sign agrees with this fast flow, "
        "the ETF-vs-NAV displacement is being transacted NOW: buy programs "
        "lifting the ETF above its IOPV (or sell programs pressing it "
        "below) are the same agents creating the premium movement. AP "
        "creation/redemption is the closing force but its basket leg "
        "executes over minutes, so on 15-60s horizons the confirmed flow "
        "dominates and the ETF displacement CONTINUES in the velocity "
        "direction. Value carries the velocity sign (predicted positive "
        "RankIC at the short horizons, decaying as arbitrage catches up "
        "toward 900s). Disagreement rows are exactly zero. Distinct from "
        "premium_vel_x_oir_agree (book-state backing: oir is a level of "
        "quote imbalance; ofi_15s is a FLOW of book changes -- a different "
        "economic lens and a faster one) and from the dead R2 "
        "iopv_vel_x_ofi_z (two-sided z of the velocity x ofi_60s product; "
        "here the gate is one-sided, fast-horizon, and magnitude-weighted)."
    ),
    info_set="iopv_velocity, ofi_15s",
    inspiration=(
        "iter-003 R8-B family brief direction 1: premium velocity gated by "
        "order-flow directional confirmation, using the fast 15s "
        "book-delta flow lens."
    ),
    compute=compute,
)
