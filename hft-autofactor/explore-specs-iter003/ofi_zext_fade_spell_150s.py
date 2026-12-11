"""Explore-lane prototype spec (iter-003 round 17, family R17C).

ofi_zext_fade_spell_150s: FADE-STATE spell age on the weak-memory executed-flow
base -- the live length of the CURRENT unbroken ofi fade episode (the trailing-
150s peak of |z_300(ofi_15s)| reached >= 1.5sigma and the current magnitude
still sits >= 1.0sigma below that peak), signed OPPOSITE the current
z-direction; zero outside an active fade spell.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
W2 = 50            # 50 x 3s rows = 150s trailing peak window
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
    """(-sign(z)) x current unbroken ofi fade-state spell length (rows)."""
    zf = _z(pl.col("ofi_15s"), W)
    mag = zf.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * (-zf.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_spell_150s",
    mechanism=(
        "Fade-state spell age on the weak-memory executed-flow base: "
        "the number of consecutive 3s rows the ofi fade state -- the "
        "trailing-150s peak of |z_300(ofi_15s)| reached at least "
        "1.5sigma AND the current magnitude still sits at least 1.0sigma "
        "below that peak -- has held WITHOUT INTERRUPTION right now, "
        "signed OPPOSITE the current z-direction; zero outside an "
        "active fade spell; warm-up null. The R16A spell-age law: the "
        "WEAKER the base's memory (the more intermittent its gate), the "
        "larger the divergence between the live spell age and the "
        "trailing-share statistic. Executed aggressor flow (ofi_15s) is "
        "bursty by construction -- far more intermittent than the "
        "resting-book touchconc base on which the fade spell was first "
        "admitted (rho 0.9298 replacement of the window form) -- so the "
        "live first-passage duration SINCE the taker-flow extremity "
        "started retiring is maximally differentiated from the trailing "
        "share. Each additional unbroken row is another refresh at which "
        "the aggressive flow did NOT re-extend, so a lengthening ofi "
        "fade spell is sustained taker withdrawal, not a one-tick dip. "
        "Predicted NEGATIVE RankIC at 15-300s under the opposite-sign "
        "convention; dedup rho against the admitted ofi_zext_fade_150s "
        "magnitude parent and the ofi regime-difference sibling is the "
        "primary death channel."
    ),
    info_set="ts_ms, ofi_15s",
    inspiration=(
        "iter-003 R17C brief direction 3: fade spell transplant to the "
        "weak-memory ofi base -- the touchconc fade spell lived at rho "
        "0.9298; ofi's burstier gate should widen the spell-vs-trailing "
        "divergence."
    ),
    compute=compute,
)
