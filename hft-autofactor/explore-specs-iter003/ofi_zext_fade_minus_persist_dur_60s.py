"""Explore-lane prototype spec (iter-003 round 17, family R17B).

ofi_zext_fade_minus_persist_dur_60s: FADE x PERSIST regime DIFFERENCE on the
aggressor-flow base at the FAST share window -- trailing-60s share of rows in
the fade state MINUS trailing-60s share of rows in the persist state of
|z_300(ofi_15s)|, state-signed. Window sibling of the admitted R16C ofi
difference at 150s; the ofi fade chain has live single legs at BOTH 60s and
150s, so the 60s balance window is a requested window scan with precedent.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (fast balance)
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
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zo.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_minus_persist_dur_60s",
    mechanism=(
        "Fast-window regime balance of extremity's two faces on the "
        "EXECUTED-flow base: the trailing-60s share of rows in the fade "
        "state (recent peak of |z_300(ofi_15s)| >= 1.5sigma now decayed "
        "by >= 1.0sigma) MINUS the trailing-60s share of rows in the "
        "persist state (|z_300| >= 1.5sigma), signed so fade dominance "
        "points OPPOSITE the current z-direction and persist dominance "
        "along it. R16C proved the difference template on this exact "
        "base at the 150s window (admitted, panel corr 0.220 vs "
        "ofi_60s); this is the brief's requested 60s window scan. The "
        "60s balance answers a faster question than the 150s: did the "
        "last minute of aggressor flow spend itself unwinding its own "
        "extremity or still pressing it -- marginal-aggressor "
        "exhaustion on a one-minute clock precedes the two-and-a-half-"
        "minute read, so the short window can carry increment even "
        "where the shares correlate. Precedent for window siblings "
        "coexisting on this base: ofi_zext_fade_60s and "
        "ofi_zext_fade_150s are BOTH admitted. Gate: purged day-blocked "
        "walk-forward, 55d train / 10d OOS + 1d embargo; per horizon "
        "IS+OOS Newey-West |t| >= 2.0, retention >= 0.5 same sign, |IS "
        "mean IC| >= 0.03 and |OOS mean IC| >= 0.03; panel |Spearman| "
        "<= 0.85; pooled dedup |Spearman| <= 0.85 -- the admitted 150s "
        "difference sibling and the ofi magnitude fade legs are the "
        "main dedup walls; the |mean IC| >= 0.03 floor on the binary-"
        "share carrier is the second. Warm-up null."
    ),
    info_set="ofi_15s",
    inspiration=(
        "iter-003 R17B brief direction 1/2: window scan of the R16C "
        "fade-minus-persist difference on the ofi base -- 60s balance "
        "window vs the admitted 150s."
    ),
    compute=compute,
)
