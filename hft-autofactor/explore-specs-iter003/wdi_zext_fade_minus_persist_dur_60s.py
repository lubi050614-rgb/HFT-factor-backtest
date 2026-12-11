"""Explore-lane prototype spec (iter-003 round 17, family R17B).

wdi_zext_fade_minus_persist_dur_60s: FADE x PERSIST regime DIFFERENCE on the
depth-weighted base -- trailing-60s share of rows in the fade state MINUS
trailing-60s share of rows in the persist state of |z_300(wdi)|, signed so
fade dominance predicts the move OPPOSITE the current extremity and persist
dominance predicts continuation along it. Ports the R16C difference template
(winner on touchconc, rho 0.956 true-replacement of the fade single leg) to
the wdi base at its 60s sweet window; targets the R16 watchlist pair
wdi_zext_fade_dur_60s x wdi_zext_fade_60s rho 0.849.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 60s peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade_share60 - persist_share60) x (-sign(z)); state-signed."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zw.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_minus_persist_dur_60s",
    mechanism=(
        "Regime balance of extremity's two faces on the depth-weighted "
        "base: the trailing-60s share of rows in the fade state (recent "
        "peak of |z_300(wdi)| >= 1.5sigma now decayed by >= 1.0sigma) "
        "MINUS the trailing-60s share of rows in the persist state "
        "(|z_300| >= 1.5sigma), signed so fade dominance points OPPOSITE "
        "the current z-direction and persist dominance along it. The "
        "difference template was PROVEN in R16C on the touchconc base: "
        "the admitted fade-minus-persist 150s carrier (IC -0.1654, t "
        "-14.90) true-replaced its fade single leg at rho 0.956, and the "
        "ofi twin was admitted too -- the two regime carriers move in "
        "NEGATIVE-rho opposition, so their balance is itself regime "
        "information with more edge than either face alone. On wdi the "
        "fade leg exists (admitted dur_60s, t -19.34) but NO persist leg "
        "has ever been built, so the difference is not a recombination "
        "of two admitted parents here -- the persist share is genuinely "
        "new content. A one-minute span whose depth-weighted tilt spent "
        "its time UNWINDING rather than HOLDING has crossed from "
        "commitment to exhaustion across the whole displayed reserve; "
        "the balance tips before either share alone registers it. The "
        "wdi fade chain keeps its base-specific 60s sweet window (the "
        "150s upgrade was swallowed by the 60s parent in R15 -- a dead "
        "direction explicitly avoided). Also the R16 watchlist target: "
        "wdi_zext_fade_dur_60s x wdi_zext_fade_60s sit at rho 0.849, in "
        "replacement range, and a difference carrier orthogonal to BOTH "
        "single legs can supersede them. Gate: purged day-blocked walk-"
        "forward, 55d train / 10d OOS + 1d embargo; per horizon IS+OOS "
        "Newey-West |t| >= 2.0, retention >= 0.5 same sign, |IS mean "
        "IC| >= 0.03 and |OOS mean IC| >= 0.03; panel |Spearman| <= "
        "0.85; pooled dedup |Spearman| <= 0.85 -- rho against the "
        "admitted wdi fade legs is the primary death channel. Warm-up "
        "null."
    ),
    info_set="wdi",
    inspiration=(
        "iter-003 R17B brief direction 1: port the R16C fade-minus-"
        "persist DIFFERENCE template to the wdi base at its 60s sweet "
        "window; direction 5 watchlist target (wdi fade legs at rho "
        "0.849 enter replacement range)."
    ),
    compute=compute,
)
