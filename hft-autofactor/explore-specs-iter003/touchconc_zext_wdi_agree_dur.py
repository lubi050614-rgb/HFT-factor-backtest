"""Explore-lane prototype spec (iter-003 R13, family R13B).

touchconc_zext_wdi_agree_dur: trailing 300s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5 AND z_300(wdi) shares the extremity's
sign, signed by the extremity direction -- depth-weighted lens confirmation
of sustained extremity (twin of the admitted oir-agree duration).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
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
    """sign(touch z) x trailing share of wdi-confirmed |z|>=1.5 rows."""
    zc = _z(_touch_conc_asym(), W)
    zw = _z(pl.col("wdi"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zw.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_wdi_agree_dur",
    mechanism=(
        "Sustained depth-weighted-confirmed extremity is a regime: the "
        "trailing-300s share of rows where |z_300(touch-concentration "
        "asymmetry)| >= 1.5 AND z_300(wdi) shares the extremity's sign, "
        "signed by the extremity direction; warm-up null, never "
        "zero-filled. The admitted oir-agree duration confirms "
        "persistence with the top-of-book resting regime; the wdi lens "
        "instead asks whether the full five-level queue MASS leaned "
        "with the stretched touch over the same five minutes. Minutes "
        "of extremity with near-book mass continuously behind it "
        "cannot be a spoof cycle -- spoofed size flickers and leaves "
        "the deep queue untouched -- so this is real stacked interest "
        "holding its ground, and the signed direction continues. "
        "Predicted positive RankIC at 15-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, wdi",
    inspiration=(
        "iter-003 R13B direction (b): persistence x lens confirmation "
        "-- the wdi-lens twin of the admitted oir-confirmed extremity "
        "persistence duration."
    ),
    compute=compute,
)
