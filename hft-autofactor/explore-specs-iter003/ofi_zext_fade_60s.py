"""Explore-lane prototype spec (iter-003 round 14, family R14D).

ofi_zext_fade_60s: FADE chain on a NEW base -- the drop of the current
|z_300(ofi_15s)| below its trailing-60s peak, signed OPPOSITE the current
z-direction. Aggressor-flow extremity that is actively relaxing marks taker
exhaustion; price drifts against the flow pile.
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
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zo.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_60s",
    mechanism=(
        "Decay of aggressor-flow extremity is taker exhaustion: the drop "
        "of the current |z_300(ofi_15s)| below its trailing-60s peak, "
        "signed OPPOSITE the current z-direction; rows sitting at a "
        "fresh 60s peak emit exactly zero. The admitted touchconc "
        "zext_fade proved that 'extreme state decaying' carries "
        "contrarian continuation information on the touch-concentration "
        "carrier; this ports the chain to the executed aggressor-flow "
        "layer. An order-flow imbalance that was stretched beyond its "
        "recent self and has relaxed within the last minute marks the "
        "aggressive side running out of willing aggressors -- the "
        "imbalance pulse is spent, and price drifts AGAINST the flow "
        "pile's sign as the marginal taker flips. Predicted NEGATIVE "
        "RankIC at 15-60s under the opposite-sign convention, matching "
        "the touchconc fade family's realized sign; warm-up null."
    ),
    info_set="ofi_15s",
    inspiration=(
        "iter-003 R14D brief direction (d): zext fade chain on a new "
        "base -- does 'extreme state decaying' carry contrarian "
        "information on the ofi carrier beyond touch concentration?"
    ),
    compute=compute,
)
