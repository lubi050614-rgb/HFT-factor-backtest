"""Explore-lane prototype spec (iter-003 round 14, family R14D).

wdi_zext_fade_60s: FADE chain on a NEW base -- the drop of the current
|z_300(wdi)| below its trailing-60s peak, signed OPPOSITE the current
z-direction. Depth-weighted imbalance extremity that is actively relaxing
marks reserve withdrawal; price drifts against the pile.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 20   # 20 x 3s rows = 60s trailing peak window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(peak60 |z| - |z|) * (-sign(z)); fresh peaks emit exactly 0.0."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zw.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_60s",
    mechanism=(
        "Decay of depth-weighted imbalance extremity is reserve "
        "withdrawal: the drop of the current |z_300(wdi)| below its "
        "trailing-60s peak, signed OPPOSITE the current z-direction; "
        "rows sitting at a fresh 60s peak emit exactly zero. The "
        "admitted touchconc zext_fade proved that 'extreme state "
        "decaying' carries contrarian continuation information on the "
        "touch-concentration carrier; this ports the chain to the "
        "5-level depth-weighted imbalance layer. A depth imbalance that "
        "was stretched beyond its recent self and has relaxed within the "
        "last minute marks one-sided resting depth being pulled across "
        "the whole visible book -- the supporting reserve wall thins, "
        "and price drifts AGAINST the pile's sign. wdi is a distinct "
        "5-level depth carrier, not the oir touch proxy, so this tests "
        "whether the fade chain generalizes off the executable layer. "
        "Predicted NEGATIVE RankIC at 15-60s under the opposite-sign "
        "convention; warm-up null."
    ),
    info_set="wdi",
    inspiration=(
        "iter-003 R14D brief direction (d): zext fade chain on a new "
        "base -- does 'extreme state decaying' carry contrarian "
        "information on the wdi carrier beyond touch concentration?"
    ),
    compute=compute,
)
