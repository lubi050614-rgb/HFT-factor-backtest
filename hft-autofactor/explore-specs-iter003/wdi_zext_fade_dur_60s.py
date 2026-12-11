"""Explore-lane prototype spec (iter-003 round 16, family R16C).

wdi_zext_fade_dur_60s: FADE DURATION substrate on the depth-weighted base
-- the trailing-60s SHARE of rows in the fade state (a >=1.5sigma peak of
|z_300(wdi)| decayed by >=1.0sigma), signed OPPOSITE the current
z-direction. The wdi fade chain keeps its 60s sweet window.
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
    """(-sign(z)) x trailing-60s share of rows in the wdi fade state."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select((share * (-zw.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s",
    mechanism=(
        "Duration-ification of the contrarian fade on the depth-weighted "
        "base: the trailing-60s SHARE of rows in the fade state -- the "
        "recent 60s peak of |z_300(wdi)| reached at least 1.5sigma AND "
        "the current magnitude sits at least 1.0sigma below that peak -- "
        "signed OPPOSITE the current z-direction. The fade sweet window "
        "is base-specific: touchconc >= 150s, ofi 150s, but wdi's "
        "magnitude-fade chain settled at 60s (the 150s upgrade was "
        "swallowed by the 60s parent in R15), so the dur substrate is "
        "ported at 60s only. A one-minute span dominated by depth-"
        "weighted unwinding is the visible reserve being pulled across "
        "the whole displayed book in real time -- the supporting wall "
        "thinning across many refreshes rather than a single fast pull "
        "-- and time-spent-in-state is the substrate that turned "
        "magnitude fade into a regime signal on the touchconc base. "
        "Predicted NEGATIVE RankIC at 15-60s under the opposite-sign "
        "convention; the |mean IC| >= 0.03 floor on the binary-share "
        "carrier and rho against wdi_zext_fade_60s (magnitude parent) "
        "are the main death channels. Warm-up null."
    ),
    info_set="wdi",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 4: port the "
        "fade_dur FORM to bases where fade is untested -- wdi base at "
        "its 60s sweet window (explicitly not 150s)."
    ),
    compute=compute,
)
