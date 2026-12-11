"""Explore-lane prototype spec (iter-003 round 15, family R15C).

touchconc_zext_fade_300s: FADE chain window extension on the champion base
-- the drop of the current |z_300(touch-conc asymmetry)| below its
trailing-300s peak, signed OPPOSITE the current z-direction. Fade windows
keep extending (60s -> 150s both live); unlike persist, fade has no known
60s cap.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window (== peak window)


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
    """(peak300 |z| - |z|) * (-sign(z)); fresh peaks emit exactly 0.0."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W, min_samples=W)
    fade = peak - mag
    return part.select((fade * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_300s",
    mechanism=(
        "Does the fade window extend to five minutes? The drop of the "
        "current |z_300(touch-concentration asymmetry)| below its "
        "trailing-300s peak, signed OPPOSITE the current z-direction; "
        "rows sitting at a fresh 300s peak emit exactly zero. The fade "
        "chain's live window has only ever extended: 60s admitted, then "
        "150s REPLACED it on the touchconc base -- unlike persist, which "
        "caps hard at 60s. The 300s peak window captures the unwinding of "
        "a once-stretched executable wall measured against the whole "
        "recent regime: interest that was extreme any time in the last "
        "five minutes and has since decayed marks a completed or "
        "abandoned commitment, and price keeps drifting AGAINST the "
        "pile's sign while the decay is in progress. Predicted NEGATIVE "
        "RankIC at 15-900s under the opposite-sign convention; rho "
        "against the admitted 150s parent (nested peak window) is the "
        "main death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15C brief direction (d): zext fade chain window "
        "extension -- does the live touchconc fade window stretch from "
        "150s to 300s?"
    ),
    compute=compute,
)
