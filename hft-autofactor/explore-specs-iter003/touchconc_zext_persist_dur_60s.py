"""Explore-lane prototype spec (iter-003 R13, family R13B).

touchconc_zext_persist_dur_60s: trailing 60s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5, signed by the current z-sign --
fast-window extremity persistence (a full minute of one-sided residency at
the executable price).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing persistence share window
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign(touch z) x trailing-60s share of rows with |z| >= 1.5."""
    zc = _z(_touch_conc_asym(), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W2, min_samples=W2)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur_60s",
    mechanism=(
        "Fast-window structural extremity: the trailing-60s share of rows "
        "where |z_300(touch-concentration asymmetry)| >= 1.5, signed by "
        "the current z-direction; warm-up null, never zero-filled. The "
        "admitted touchconc_zext_persist_dur integrates extremity "
        "residency over five minutes and reads slow structural regimes; "
        "the one-minute window isolates the RECENT residency spell -- a "
        "touch that has held beyond 1.5sigma through the last twenty "
        "quote refreshes is re-posted interest surviving an active "
        "refresh cycle right now, the freshest possible read of "
        "committed one-sidedness before it ages into the slower "
        "measure. Recent sustained extremity continues in its sign "
        "direction. Predicted positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13B direction (b): zext persistence measured over "
        "other windows -- the 60s counterpart of the admitted 300s "
        "persistence duration."
    ),
    compute=compute,
)
