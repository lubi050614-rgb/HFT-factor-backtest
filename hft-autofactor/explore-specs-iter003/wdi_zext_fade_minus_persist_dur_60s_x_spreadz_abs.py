"""Explore-lane prototype spec (iter-003 round 17, family R17B).

wdi_zext_fade_minus_persist_dur_60s_x_spreadz_abs: the wdi-base regime
DIFFERENCE (fade share - persist share over the 60s sweet window,
state-signed) multiplied by |z_300(quoted_spread_ticks)| -- the spread-z
ret>1 OOS-enhancement law applied to the new wdi difference carrier.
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
    """(fade60 - persist60) x (-sign(z_wdi)) x |z_300(spread)|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        ((fade_share - persist_share) * (-zw.sign()) * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_minus_persist_dur_60s_x_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the NEW wdi regime DIFFERENCE: the "
        "wdi-base fade-minus-persist 60s carrier (fade share MINUS "
        "persist share of |z_300(wdi)|, state-signed) multiplied by "
        "|z_300(quoted_spread_ticks)|. Weighting is the brief's lever for "
        "making a window/base variant carry increment past its parents "
        "instead of being swallowed: the unweighted wdi difference and the "
        "unweighted touchconc 150s champion both risk rho >= 0.85 against "
        "admitted fade legs, but a spread-regime multiplier reshapes the "
        "carrier so the rare-spread episodes dominate the rank. When the "
        "depth-weighted commit-vs-unwind balance tips under an UNUSUAL "
        "spread state, the decision is costly and deliberate (wide) or "
        "urgent (tight), so the balance read there is the informative "
        "one; constant-spread windows map to neutral zero. The spread-z "
        "axis is the one with a ret>1 OOS-enhancement law through R16. "
        "Gate: purged day-blocked walk-forward, 55d train / 10d OOS + 1d "
        "embargo; per horizon IS+OOS Newey-West |t| >= 2.0, retention >= "
        "0.5 same sign, |IS mean IC| >= 0.03 and |OOS mean IC| >= 0.03; "
        "panel |Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85 -- rho "
        "against the unweighted wdi difference sibling and the admitted "
        "wdi fade legs is the primary death channel. Warm-up null."
    ),
    info_set="wdi, quoted_spread_ticks",
    inspiration=(
        "iter-003 R17B brief direction 3: difference x weighting -- the "
        "new wdi 60s difference carrier weighted by |z_300(quoted_spread_"
        "ticks)|, the spread-z ret>1 law, to add increment past the "
        "window/base parents."
    ),
    compute=compute,
)
