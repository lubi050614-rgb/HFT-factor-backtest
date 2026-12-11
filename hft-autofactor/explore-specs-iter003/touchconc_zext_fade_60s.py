"""Explore-lane prototype spec (iter-003 R13, family R13B).

touchconc_zext_fade_60s: decay-of-extremity form -- the drop of the current
|z_300(touch-conc asymmetry)| below its trailing-60s peak, signed OPPOSITE
the current z-direction: an actively unwinding extremity (commitment being
withdrawn) predicts reversion against the pile's sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 20   # 20 x 3s rows = 60s trailing peak window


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
    """(peak60 |z| - |z|) * (-sign(z)); fresh peaks emit exactly 0.0."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_60s",
    mechanism=(
        "Decay of extremity is commitment leaving: the drop of the "
        "current |z_300(touch-concentration asymmetry)| below its "
        "trailing-60s peak, signed OPPOSITE the current z-direction; "
        "rows sitting at a fresh peak emit exactly zero. The admitted "
        "persistence duration owns the complement -- extremity that "
        "PERSISTS is re-posted structure and continues. This owns the "
        "unwinding rows: a touch that was stretched beyond its recent "
        "self and has relaxed within the last minute marks real "
        "interest being PULLED, not refreshed. When the one-sided "
        "executable wall thins, the price support it provided leaves "
        "with it, so price drifts AGAINST the pile's sign. A bid-side "
        "extremity actively fading (positive z, positive fade -> "
        "negative value) predicts downward drift and vice versa. "
        "Predicted positive RankIC at 15-60s under this opposite-sign "
        "convention."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13B direction (b): decay-of-extremity form -- the "
        "unwinding complement of the admitted zext persistence "
        "duration family."
    ),
    compute=compute,
)
