"""Explore-lane prototype spec (iter-003 round 17, family R17C).

wdi_zext_fade_spell_60s: FADE-STATE spell age on the depth-weighted base at its
60s sweet window -- the live length of the CURRENT unbroken wdi fade episode
(the trailing-60s peak of |z_300(wdi)| reached >= 1.5sigma and the current
magnitude still sits >= 1.0sigma below that peak), signed OPPOSITE the current
z-direction; zero outside an active fade spell.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
W2 = 20            # 20 x 3s rows = 60s trailing peak window (wdi sweet spot)
GATE = 1.5         # |z_300| extremity the recent peak must have reached
DROP = 1.0         # |z_300| decay below that peak marking the fade state
MS_PER_ROW = 3000.0  # snapshots are 3s apart


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x current unbroken wdi fade-state spell length (rows)."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * (-zw.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_spell_60s",
    mechanism=(
        "Fade-state spell age on the depth-weighted base at its 60s "
        "sweet window: the number of consecutive 3s rows the wdi fade "
        "state -- the trailing-60s peak of |z_300(wdi)| reached at "
        "least 1.5sigma AND the current magnitude still sits at least "
        "1.0sigma below that peak -- has held WITHOUT INTERRUPTION "
        "right now, signed OPPOSITE the current z-direction; zero "
        "outside an active fade spell; warm-up null. The wdi fade sweet "
        "window is 60s (the 150s upgrade was swallowed by the 60s "
        "parent in R15), so the spell form is ported at 60s only. The "
        "live first-passage duration SINCE the depth-weighted reserve "
        "started retiring is differentiated from the admitted "
        "trailing-share wdi_zext_fade_dur_60s: a spell counts the "
        "current unbroken unwinding stretch in real time, while the "
        "share measures how much of the last minute was spent unwinding. "
        "Each additional unbroken row is another refresh at which the "
        "depth wall did NOT re-extend, so a lengthening wdi fade spell "
        "is sustained visible-reserve withdrawal. Predicted NEGATIVE "
        "RankIC at 15-60s under the opposite-sign convention; dedup rho "
        "against the admitted wdi_zext_fade_dur_60s share parent and "
        "the wdi_zext_fade_60s magnitude parent (itself on the R16 "
        "watchlist at rho 0.849) is the primary death channel."
    ),
    info_set="ts_ms, wdi",
    inspiration=(
        "iter-003 R17C brief direction 3: fade spell transplant to the "
        "wdi base at its 60s sweet window -- live-age form of the "
        "admitted wdi fade duration carrier."
    ),
    compute=compute,
)
