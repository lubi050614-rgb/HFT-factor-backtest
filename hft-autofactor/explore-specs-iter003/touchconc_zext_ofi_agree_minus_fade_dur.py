"""Explore-lane prototype spec (iter-003 round 17, family R17B).

touchconc_zext_ofi_agree_minus_fade_dur: a NEW opposing-structure pair on
the touch-conc base -- trailing-300s share of FLOW-CONFIRMED extremity rows
(|z_300(touch-conc)| >= 1.5 AND z_300(ofi_15s) shares the sign) MINUS the
trailing-300s share of FADE rows (peak >= 1.5 decayed by >= 1.0), signed by
the extremity direction. Arrival-validated commitment vs exhaustion decay:
two faces of the same extremity regime, differenced.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window AND both share windows
W2 = 100    # 100 x 3s rows = 300s trailing peak window for the fade state
GATE = 1.5  # |z_300| extremity threshold (both states)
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
    """sign(z) x (ofi-agree-extreme share300 - fade share300)."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    mag = zc.abs()
    agree = ((mag >= GATE) & (zc.sign() == zf.sign())).fill_null(False)
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    agree_share = agree.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((agree_share - fade_share) * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_minus_fade_dur",
    mechanism=(
        "Arrival-validated commitment MINUS exhaustion decay: the "
        "trailing-300s share of rows where |z_300(touch-concentration)| "
        ">= 1.5 AND z_300(ofi_15s) shares the extremity's sign (the "
        "admitted ofi-agree-extreme state) MINUS the trailing-300s share "
        "of FADE rows (recent peak >= 1.5sigma now decayed by >= "
        "1.0sigma), signed by the extremity direction -- a NEW opposing-"
        "structure pair in the R16C difference template. The two states "
        "are the faces of extremity's lifecycle: an extreme CONTINUALLY "
        "validated by fresh same-side aggressor arrivals is a self-"
        "reinforcing programme (continuation along z), while an extreme "
        "that peaked and is DECAYING without that validation is "
        "exhaustion (reversal against z). They are not complements -- a "
        "window can be rich in neither (quiet tape) or mixed -- so the "
        "difference leaves a genuine residual balance rather than a "
        "linear rescaling of one parent, the exact property that let the "
        "fade-minus-persist difference true-replace its stronger parent "
        "at rho 0.956 in R16. Positive balance = the extremity is being "
        "paid to stay; negative balance = it is being left to die. "
        "Predicted POSITIVE RankIC at 15-900s (agree side carries the "
        "edge, both terms point along the true predicted move under "
        "their own hypotheses); the gate accepts either sign. Dedup "
        "walls: admitted touchconc_zext_ofi_agree_dur parent and the "
        "fade family. Gate: purged day-blocked walk-forward, 55d train / "
        "10d OOS + 1d embargo; per horizon IS+OOS Newey-West |t| >= 2.0, "
        "retention >= 0.5 same sign, |IS mean IC| >= 0.03 and |OOS mean "
        "IC| >= 0.03; panel |Spearman| <= 0.85; pooled dedup |Spearman| "
        "<= 0.85. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R17B brief direction 4: new opposing-structure pair -- "
        "zext_ofi_agree_dur MINUS zext_fade_dur on the touchconc base, "
        "the difference template applied to flow-confirmation vs decay."
    ),
    compute=compute,
)
