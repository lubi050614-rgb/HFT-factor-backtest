"""Explore-lane prototype spec (iter-003 round 17, family R17B).

touchconc_zext_fade_minus_persist_dur_150s_x_spreadz_abs: the R16C champion
regime DIFFERENCE (fade share - persist share over 150s on the touch-conc
base, state-signed) multiplied by |z_300(quoted_spread_ticks)| -- the
spread-z ret>1 OOS-enhancement law applied to the difference carrier.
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
    """(fade150 - persist150) x (-sign(z)) x |z_300(spread)|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_150s_x_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the proven regime DIFFERENCE: the "
        "R16C champion touchconc fade-minus-persist 150s carrier (fade "
        "share MINUS persist share of |z_300(touch-conc)|, state-signed, "
        "IC -0.1654 t -14.90, true-replaced the fade single leg) "
        "multiplied by |z_300(quoted_spread_ticks)| -- the one weighting "
        "axis with a ret>1 OOS-enhancement LAW through R3/R4/R13/R14/R16 "
        "(seven ret>1 composites in R16 alone), never yet applied to the "
        "difference template. The regime balance is conviction-weighted: "
        "when the quote is UNUSUALLY WIDE, displaying one-sided top-of-"
        "book interest is expensive, so a commit-or-unwind decision "
        "taken there is deliberate and costly; when UNUSUALLY TIGHT, "
        "urgency makes the same balance informative; constant-spread "
        "windows map to neutral zero, concentrating the carrier in rare-"
        "spread episodes where the fade-vs-persist tipping point has "
        "price consequences. Predicted same-sign RankIC as the parent at "
        "15-300s with ret>1 OOS enhancement; rho against the admitted "
        "150s difference parent is the primary death channel -- the "
        "spread-z multiplier must add the increment. Gate: purged day-"
        "blocked walk-forward, 55d train / 10d OOS + 1d embargo; per "
        "horizon IS+OOS Newey-West |t| >= 2.0, retention >= 0.5 same "
        "sign, |IS mean IC| >= 0.03 and |OOS mean IC| >= 0.03; panel "
        "|Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. Warm-up "
        "null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, quoted_spread_ticks",
    inspiration=(
        "iter-003 R17B brief direction 3: difference x weighting -- the "
        "R16C champion difference carrier weighted by |z_300(quoted_"
        "spread_ticks)|, the spread-z ret>1 law."
    ),
    compute=compute,
)
