"""Explore-lane prototype spec (iter-003 round 17, family R17B).

touchconc_zext_fade_minus_persist_dur_300s: FADE x PERSIST regime DIFFERENCE
on the touch-concentration base at the LONG share window -- trailing-300s
fade share MINUS trailing-300s persist share of |z_300(touch-conc)|,
state-signed. Window scan of the R16C champion (150s) toward the long
balance clock.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window AND share window (long balance)
W2 = 100    # 100 x 3s rows = 300s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 300s peak marking the fade state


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
    """(fade_share300 - persist_share300) x (-sign(z)); state-signed."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_300s",
    mechanism=(
        "Long-window regime balance of extremity's two faces on the "
        "touch-concentration base: the trailing-300s share of rows in "
        "the fade state (recent peak of |z_300(touch-conc)| >= 1.5sigma "
        "now decayed by >= 1.0sigma) MINUS the trailing-300s share of "
        "rows in the persist state (|z_300| >= 1.5sigma), signed so fade "
        "dominance points OPPOSITE the current z-direction and persist "
        "dominance along it. The 150s sibling was the R16C champion; "
        "this is the brief's requested long-window scan. The 300s "
        "balance integrates the commitment-vs-exhaustion ledger over a "
        "full five minutes -- roughly one complete positioning cycle -- "
        "so it carries the SLOW regime memory that the 150s carrier "
        "half-smooths: a window that has NET unwound over five minutes "
        "is a different object from one that is mid-flip, even if both "
        "read fade-dominant on the 150s clock. Long dur substrates are "
        "the ones that differentiated most from their parents in the "
        "spell-vs-meanrun lineage. Gate: purged day-blocked walk-"
        "forward, 55d train / 10d OOS + 1d embargo; per horizon IS+OOS "
        "Newey-West |t| >= 2.0, retention >= 0.5 same sign, |IS mean "
        "IC| >= 0.03 and |OOS mean IC| >= 0.03; panel |Spearman| <= "
        "0.85; pooled dedup |Spearman| <= 0.85 -- the admitted 150s "
        "difference champion and the touchconc fade/persist single legs "
        "are the dedup walls; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R17B brief direction 2: window scan of the R16C "
        "touchconc fade-minus-persist difference -- 300s balance window "
        "vs the admitted 150s champion."
    ),
    compute=compute,
)
