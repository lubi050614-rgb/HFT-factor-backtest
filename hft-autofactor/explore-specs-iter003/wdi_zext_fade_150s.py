"""Explore-lane prototype spec (iter-003 round 15, family R15C).

wdi_zext_fade_150s: FADE chain window upgrade on the live wdi base -- the
drop of the current |z_300(wdi)| below its trailing-150s peak, signed
OPPOSITE the current z-direction. The admitted parent uses the 60s peak
window.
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
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zw.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_150s",
    mechanism=(
        "Slow reserve withdrawal on the live fade base: the drop of the "
        "current |z_300(wdi)| below its trailing-150s peak, signed "
        "OPPOSITE the current z-direction; rows sitting at a fresh 150s "
        "peak emit exactly zero. The admitted parent (wdi_zext_fade_60s, "
        "realized negative, t -14.5) reads unwinding over one minute; the "
        "150s peak window integrates reserve withdrawal across two and a "
        "half minutes -- a once-stretched depth-weighted wall being "
        "systematically thinned across many quote refreshes rather than a "
        "single fast pull. A slow, deliberate withdrawal of one-sided "
        "resting depth is repricing of intent, and price drifts AGAINST "
        "the pile's sign over the matching slower horizons. Predicted "
        "NEGATIVE RankIC at 15-300s under the opposite-sign convention; "
        "rho against the admitted 60s parent is the main death channel. "
        "Warm-up null."
    ),
    info_set="wdi",
    inspiration=(
        "iter-003 R15C brief direction (d): zext fade chain window "
        "upgrade -- the admitted wdi_zext_fade_60s at the 150s peak "
        "window."
    ),
    compute=compute,
)
