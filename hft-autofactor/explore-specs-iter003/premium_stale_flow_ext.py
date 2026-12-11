"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_stale_flow_ext: stale-anchor arbitrage window -- extreme book flow
(|z_300(ofi_60s)| >= 1.5) while premium velocity is FLAT
(|z_300(iopv_velocity)| <= 0.5); value is the flow z, else exactly zero.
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
    """z_ofi gated by extreme-flow AND flat-premium-velocity; warm-up null."""
    zf = _z(pl.col("ofi_60s"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    gate = ((zf.abs() >= 1.5) & (zv.abs() <= 0.5)).cast(pl.Float64)
    return part.select((zf * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_stale_flow_ext",
    mechanism=(
        "Stale-anchor arbitrage window: extreme book flow (|z_300(ofi_60s)| "
        ">= 1.5) while premium velocity stays FLAT "
        "(|z_300(iopv_velocity)| <= 0.5). The IOPV is computed from "
        "constituent quotes; when informed programs reprice the STAR-50 "
        "basket through the ETF first (cheaper, single-leg, no basket "
        "assembly), heavy ETF book flow moves the price while the anchor "
        "has not yet caught up -- or APs are actively pinning the premium "
        "near zero by absorbing the flow. Either way, extreme flow with a "
        "flat premium is flow that the gap has NOT yet acknowledged: "
        "informed displacement with the arbitrage clock not yet started. "
        "The premium window opens AFTER the move, so the ETF displacement "
        "CONTINUES in the flow direction while the gap catches up. Value "
        "is the flow z (sign = flow direction), predicting a positive "
        "RankIC at 15-60s. Thresholds follow the round-6 lesson "
        "(1.5sigma gates live, 3sigma kills the sample). Distinct from "
        "premium_vel_x_oir_div (velocity-vs-book SIGN opposition, no "
        "magnitude gates) and from the flow x premium-sign family "
        "(ofi_x_premium_sign gated flow by the premium LEVEL sign; here "
        "the premium side contributes its VELOCITY flatness as the "
        "timing trigger)."
    ),
    info_set="ofi_60s, iopv_velocity",
    inspiration=(
        "iter-003 R8-B family brief direction 2: flow extreme with flat "
        "premium -- the stale-anchor arbitrage window, hard-threshold "
        "gating form."
    ),
    compute=compute,
)
