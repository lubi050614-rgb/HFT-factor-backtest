"""Explore-lane prototype spec (iter-003 round 16, family R16C).

ofi_zext_fade_minus_persist_dur_150s: FADE x PERSIST regime DIFFERENCE on
the aggressor-flow base -- trailing-150s share of rows in the fade state
MINUS the trailing-150s share of rows in the persist state of
|z_300(ofi_15s)|, signed so fade dominance predicts the move OPPOSITE the
current extremity and persist dominance predicts continuation along it.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window (ofi sweet spot)
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 150s peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade_share150 - persist_share150) x (-sign(z)); state-signed."""
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zo.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_minus_persist_dur_150s",
    mechanism=(
        "Regime balance of extremity's two faces on the EXECUTED-flow "
        "base: the trailing-150s share of rows in the fade state (recent "
        "peak of |z_300(ofi_15s)| >= 1.5sigma now decayed by >= 1.0sigma) "
        "MINUS the trailing-150s share of rows in the persist state "
        "(|z_300| >= 1.5sigma), signed so fade dominance points OPPOSITE "
        "the current z-direction and persist dominance along it. The "
        "fade x persist opposition was discovered on the touchconc base "
        "(watchlist rho -0.822); on the aggressor-flow base NEITHER "
        "component exists in admitted form -- an ofi persist share has "
        "never been built and the ofi fade chain has only the magnitude "
        "form -- so the difference is not a recombination of admitted "
        "factors here but a genuinely new regime balance. A flow pile "
        "that spent the last two and a half minutes UNWINDING rather "
        "than holding its extremity has exhausted its marginal "
        "aggressors; the balance between the two spent-time shares "
        "reads the tipping point. Predicted sign follows the fade-"
        "dominance-reversal hypothesis; the gate accepts either sign. "
        "The |mean IC| >= 0.03 floor on the binary-share carrier and "
        "rho against the ofi_zext_fade_150s magnitude parent are the "
        "main death channels. Warm-up null."
    ),
    info_set="ofi_15s",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 1: signed "
        "difference fade_indicator - persist_indicator on the ofi base "
        "(150s sweet window for the ofi fade chain)."
    ),
    compute=compute,
)
