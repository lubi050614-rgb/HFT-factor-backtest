"""Explore-lane prototype spec (iter-003 round 17, family R17C).

wdi_zext_fade_dur_60s_x_volregime_abs: VOLATILITY-REGIME lens on the
depth-weighted fade duration carrier -- trailing-60s share of rows in the wdi
fade state, signed opposite the current z-direction and weighted by
|z_300(rv_300s)|. The wdi fade chain keeps its 60s sweet window.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x wdi fade share60 x |rv z|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * (-zw.sign()) * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_x_volregime_abs",
    mechanism=(
        "Volatility-regime lens on the depth-weighted fade carrier: the "
        "admitted wdi_zext_fade_dur_60s (trailing-60s share of rows in "
        "the fade state -- the recent 60s peak of |z_300(wdi)| reached "
        ">= 1.5sigma and the current magnitude sits >= 1.0sigma below "
        "that peak -- signed OPPOSITE the current z-direction) weighted "
        "by |z_300(rv_300s)|. The wdi fade sweet window is 60s (the "
        "150s upgrade was swallowed by the 60s parent in R15), so the "
        "lens is ported at 60s only. R16D proved the volregime lens is "
        "the strongest fifth-layer weight on negative-sign dur carriers; "
        "realized variance is a pure magnitude axis near-ORTHOGONAL to "
        "the depth construction of the fade share. A one-minute span "
        "dominated by depth-weighted unwinding under stretched vol is "
        "the visible reserve being pulled across the whole displayed "
        "book while turbulence is high -- the costliest withdrawal to "
        "maintain -- and under compressed vol is quiet reserve "
        "thinning; either non-routine vol state should concentrate the "
        "fade-reversal, while vol-neutral windows carry near-zero "
        "weight. Predicted NEGATIVE RankIC at 15-60s under the "
        "opposite-sign convention; dedup rho against the unweighted "
        "wdi_zext_fade_dur_60s parent (itself on the R16 watchlist at "
        "rho 0.849 vs its magnitude parent) is the primary death "
        "channel. Warm-up null."
    ),
    info_set="wdi, rv_300s",
    inspiration=(
        "iter-003 R17C brief direction 1: volregime lens transplant to "
        "the negative-sign fade dur series -- wdi base at its 60s sweet "
        "window (explicitly not 150s)."
    ),
    compute=compute,
)
