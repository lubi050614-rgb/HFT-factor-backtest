"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_oir_dur_short_contrast: trailing-60s odd-OIR share minus trailing-300s
share, signed by the odd direction -- odd-regime persistence contrast for
the resting layer (fresh intensification vs fading baseline).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND base share
WS = 20    # 20 x 3s rows = 60s trailing window for the short share
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd oir) x (60s share - 300s share) of odd-oir rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    share_long = odd.rolling_mean(window_size=W, min_samples=W)
    share_short = odd.rolling_mean(window_size=WS, min_samples=WS)
    return part.select(((share_short - share_long) * so).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_oir_dur_short_contrast",
    mechanism=(
        "Odd-regime persistence contrast, resting layer: the trailing-60s "
        "share of odd-oir rows (resting book the single dissenter against "
        "aligned flow and touch) MINUS its trailing-300s baseline, signed "
        "by the odd oir direction. A positive contrast means resting-book "
        "dissent is densifying RIGHT NOW -- the stale posture is fresh and "
        "has not yet been faded; a negative contrast means the regime is "
        "already resolving and the remaining fade is spent. Since the "
        "admitted odd-oir duration resolves against the odd layer, the "
        "unfaded remainder is largest during fresh intensification, so the "
        "signed contrast should precede moves AGAINST the odd direction: "
        "predicted NEGATIVE RankIC, strongest at short horizons. Warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 5: odd-duration derivative -- 60s vs "
        "300s persistence contrast of the admitted odd-oir cell."
    ),
    compute=compute,
)
