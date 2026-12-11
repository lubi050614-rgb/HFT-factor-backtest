"""Explore-lane prototype spec (iter-003 round 16, family R16C).

ofi_zext_fade_dur_150s: FADE DURATION substrate on the aggressor-flow base
-- the trailing-150s SHARE of rows in the fade state (a >=1.5sigma peak of
|z_300(ofi_15s)| decayed by >=1.0sigma), signed OPPOSITE the current
z-direction. The -0.1686 killer form ported to the ofi sweet window.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window (ofi sweet spot)
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x trailing-150s share of rows in the ofi fade state."""
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select((share * (-zo.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_dur_150s",
    mechanism=(
        "Duration-ification of the contrarian fade on the executed-flow "
        "base: the trailing-150s SHARE of rows in the fade state -- the "
        "recent 150s peak of |z_300(ofi_15s)| reached at least 1.5sigma "
        "AND the current magnitude sits at least 1.0sigma below that "
        "peak -- signed OPPOSITE the current z-direction. The dur form "
        "on the touchconc base realized -0.1686 (t -14.74), the killer "
        "form of the R15 fade chain; the ofi base's magnitude-fade "
        "window chain has already advanced 60s -> 150s (replacement in "
        "R15), establishing 150s as the ofi sweet window, but the DUR "
        "substrate has never been built on this base. A two-and-a-half-"
        "minute span dominated by flow unwinding is a sustained absence "
        "of marginal aggressors -- a programme completed or abandoned, "
        "not a pulse gap -- and time-spent-in-state is the substrate "
        "that turned magnitude fade into a regime signal. Predicted "
        "NEGATIVE RankIC at 15-300s under the opposite-sign convention; "
        "the |mean IC| >= 0.03 floor on the binary-share carrier and "
        "rho against ofi_zext_fade_150s (magnitude parent) are the main "
        "death channels. Warm-up null."
    ),
    info_set="ofi_15s",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 4: port the "
        "fade_dur FORM to bases where fade is untested -- ofi base at "
        "its 150s sweet window."
    ),
    compute=compute,
)
