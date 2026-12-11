"""Explore-lane prototype spec (iter-003 round 16, family R16C).

touchconc_zext_fade_minus_persist_dur_150s: FADE x PERSIST regime DIFFERENCE
on the touchconc base -- trailing-150s share of rows in the fade state
MINUS the trailing-150s share of rows in the persist state, signed so that
fade dominance predicts the move OPPOSITE the current extremity and persist
dominance predicts continuation along it.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 150s peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade_share150 - persist_share150) x (-sign(z)); state-signed."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_150s",
    mechanism=(
        "Regime balance of the two faces of extremity: the trailing-150s "
        "share of rows in the fade state (recent peak of |z_300(touch-"
        "concentration)| >= 1.5sigma now decayed by >= 1.0sigma) MINUS "
        "the trailing-150s share of rows in the persist state (|z_300| "
        "currently >= 1.5sigma), signed so fade dominance points "
        "OPPOSITE the current z-direction and persist dominance points "
        "along it. R15's watchlist produced the first NEGATIVE-rho pairs "
        "in project history: fade_dur_150s x persist_dur at -0.822 -- "
        "the two regime carriers move in opposition, so their difference "
        "is itself regime information: a window that SPENT its time "
        "unwinding rather than holding an extreme has crossed from "
        "commitment to exhaustion, and the balance tips before either "
        "share alone registers it. Equal windows keep the subtraction "
        "clean. Predicted sign follows the fade-dominance-reversal "
        "hypothesis; the gate accepts either sign, and the novel content "
        "is the residual balance. The linear inheritance is the known "
        "trap: with parent rho -0.822, the difference correlates ~0.9+ "
        "with the stronger parent, so dedup vs the admitted fade_dur_150s "
        "and persist_dur is the primary death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 1: signed "
        "difference fade_indicator - persist_indicator on the touchconc "
        "base -- when fade dominates vs persist dominates predicts "
        "opposite next moves."
    ),
    compute=compute,
)
