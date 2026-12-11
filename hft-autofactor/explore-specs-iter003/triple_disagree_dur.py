"""Explore-lane prototype spec (iter-003 R10, family R10C).

triple_disagree_dur: trailing 300s SHARE of rows where the three signs
(premium velocity z, oir z, touch-concentration z-velocity) are NOT all equal,
signed by the touch direction -- broadest cross-layer dissonance regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND dissonance share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x share of rows where the 3 layer signs differ."""
    zv = _z(pl.col("iopv_velocity"), W)   # premium velocity layer
    zo = _z(pl.col("oir"), W)             # resting book regime layer
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)               # executable touch layer
    sv, so, st = zv.sign(), zo.sign(), vc.sign()
    not_all = (~((sv == so) & (sv == st))).cast(pl.Float64)
    share = not_all.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_disagree_dur",
    mechanism=(
        "Broadest cross-layer dissonance regime: the trailing-300s SHARE of rows "
        "where the three layer signs -- premium velocity z, resting oir z, and "
        "touch-concentration 15s z-velocity -- are NOT all equal, signed by the "
        "touch direction. The R10C pairwise factors each compare two layers; this "
        "aggregates across all three at once. When the premium, the resting book, "
        "and the executable touch are not all pointing the same way for minutes, "
        "the market is in a high-dissonance regime where at least one layer is "
        "display; resolution then follows the costliest-to-maintain, most "
        "executable layer -- the touch -- so the dissonance share signed by the "
        "touch predicts the direction the regime settles. High share = unsettled "
        "multi-layer regime that resolves toward the executable layer. Predicted "
        "positive RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10C family brief: three-layer extension of the cross-layer "
        "sign-disagreement duration recipe (premium x oir x touch), signed by the "
        "executable touch as the broadest dissonance regime."
    ),
    compute=compute,
)
