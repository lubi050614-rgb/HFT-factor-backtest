"""Explore-lane prototype spec (iter-003 round 16, family R16C).

touchconc_zext_fade_x_persist_dur: FADE x PERSIST regime PRODUCT -- the
trailing-150s fade share multiplied by the trailing-300s persist share,
signed by the current z-direction. Co-occurrence of the two opposite
regimes isolates the regime-switching windows.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z AND persist share window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND fade share window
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
    """fade_share150 x persist_share300 x sign(z)."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W, min_samples=W)
    return part.select((fade_share * persist_share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_x_persist_dur",
    mechanism=(
        "Regime-switch interaction of the two faces of extremity: the "
        "trailing-150s fade share (recent peak of |z_300(touch-"
        "concentration)| >= 1.5sigma decayed by >= 1.0sigma) multiplied "
        "by the trailing-300s persist share (|z_300| >= 1.5sigma), "
        "signed by the current z-direction. The product is high only in "
        "windows where BOTH regimes were active -- extremity repeatedly "
        "forming AND decaying within the same span -- the oscillation "
        "or regime-switching windows: commitment being posted, tested, "
        "and withdrawn in cycles rather than a clean trend or a clean "
        "exhaustion. Neither pure-persist trend windows nor pure-fade "
        "aftermath windows light the product, so it isolates the "
        "churning boundary between the two regimes, with the current "
        "extremity sign supplying direction. The multiplicative form "
        "breaks the linear inheritance that threatens the difference "
        "variant. Predicted sign follows the current extremity's "
        "continuation under churn; the gate accepts either sign. The "
        "|mean IC| >= 0.03 floor on the sparsely-lit carrier and "
        "second-order magnitude are the main death channels; dedup rho "
        "against both admitted parents should be structurally muted. "
        "Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 3: product/"
        "interaction fade_dur x persist_dur -- may isolate the regime-"
        "switch moments."
    ),
    compute=compute,
)
