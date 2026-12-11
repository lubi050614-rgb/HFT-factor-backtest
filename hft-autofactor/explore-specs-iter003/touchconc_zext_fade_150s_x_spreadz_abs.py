"""Explore-lane prototype spec (iter-003 round 15, family R15C).

touchconc_zext_fade_150s_x_spreadz_abs: SPREAD-REGIME weighted fade -- the
admitted 150s touch-conc fade (drop of |z| below its trailing-150s peak,
signed opposite the z-direction) multiplied by
|z_300(quoted_spread_ticks)|. Withdrawal conviction in thick vs thin
spread regimes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 50   # 50 x 3s rows = 150s trailing peak window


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
    """fade150 x (-sign(z)) x |z_300(spread)|; fresh peaks emit 0.0."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((fade * (-zc.sign()) * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_150s_x_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the contrarian fade: the admitted "
        "touchconc_zext_fade_150s carrier (drop of |z_300(touch-conc)| "
        "below its trailing-150s peak, signed OPPOSITE the current "
        "z-direction) multiplied by |z_300(quoted_spread_ticks)| -- the "
        "one live weighting axis through R3/R4/R13, never yet applied to "
        "the fade chain. Withdrawal episodes under an unusual spread "
        "state carry extra information: when the quote is UNUSUALLY WIDE, "
        "displaying one-sided interest is expensive and its withdrawal is "
        "a deliberate costly decision; when UNUSUALLY TIGHT, urgency "
        "makes the withdrawal informative; constant-spread windows map to "
        "neutral zero, concentrating the signal in rare-spread episodes. "
        "Predicted NEGATIVE RankIC at 15-300s under the opposite-sign "
        "convention; sparsity under the |mean IC| >= 0.03 floor and rho "
        "against the admitted 150s parent are the main death channels. "
        "Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, quoted_spread_ticks",
    inspiration=(
        "iter-003 R15C brief direction (d): spread-z weighted fade -- "
        "the admitted 150s touchconc fade weighted by |z_300(quoted_"
        "spread_ticks)|."
    ),
    compute=compute,
)
