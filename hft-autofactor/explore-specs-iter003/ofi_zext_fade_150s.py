"""Explore-lane prototype spec (iter-003 round 15, family R15C).

ofi_zext_fade_150s: FADE chain window upgrade on the edge-admitted ofi base
-- the drop of the current |z_300(ofi_15s)| below its trailing-150s peak,
signed OPPOSITE the current z-direction. The 60s form was an edge admission
near the IC floor; the slower window may lift the effect.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 50   # 50 x 3s rows = 150s trailing peak window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(peak150 |z| - |z|) * (-sign(z)); fresh peaks emit exactly 0.0."""
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zo.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_150s",
    mechanism=(
        "Slow taker exhaustion on the edge fade base: the drop of the "
        "current |z_300(ofi_15s)| below its trailing-150s peak, signed "
        "OPPOSITE the current z-direction; rows sitting at a fresh 150s "
        "peak emit exactly zero. The 60s form was an edge admission "
        "(realized |IC| near the 0.03 floor at 30s); the 150s peak window "
        "integrates aggressor-flow unwinding across two and a half "
        "minutes -- an order-flow pile that took minutes to relax marks a "
        "SUSTAINED absence of marginal aggressors rather than a brief "
        "pulse gap, the slower and more deliberate the unwinding, the "
        "stronger the repricing against the flow pile's sign. The window "
        "upgrade that replaced 60s with 150s on the touchconc base may "
        "lift this base above the floor as well. Predicted NEGATIVE "
        "RankIC at 15-300s under the opposite-sign convention; the |mean "
        "IC| >= 0.03 floor and rho against the 60s sibling are the main "
        "death channels. Warm-up null."
    ),
    info_set="ofi_15s",
    inspiration=(
        "iter-003 R15C brief direction (d): zext fade chain window "
        "upgrade -- the edge-admitted ofi_zext_fade_60s at the 150s peak "
        "window."
    ),
    compute=compute,
)
