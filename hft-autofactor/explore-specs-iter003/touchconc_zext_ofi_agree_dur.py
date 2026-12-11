"""Explore-lane prototype spec (iter-003 R13, family R13B).

touchconc_zext_ofi_agree_dur: trailing 300s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5 AND z_300(ofi_15s) shares the
extremity's sign, signed by the extremity direction -- aggressor-flow lens
confirmation of sustained extremity.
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
    """sign(touch z) x trailing share of ofi-confirmed |z|>=1.5 rows."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur",
    mechanism=(
        "Sustained flow-validated extremity is an arrival regime: the "
        "trailing-300s share of rows where |z_300(touch-concentration "
        "asymmetry)| >= 1.5 AND z_300(ofi_15s) shares the extremity's "
        "sign, signed by the extremity direction; warm-up null, never "
        "zero-filled. The admitted oir-agree duration confirms "
        "persistence with the resting regime; the ofi lens asks whether "
        "fresh aggressor order flow kept arriving on the SAME side as "
        "the stretched touch for minutes. Display alone cannot hold an "
        "extreme while real marketable flow repeatedly hits the "
        "opposite side; five minutes of extremity continuously "
        "validated by one-sided aggressor arrivals is a self-"
        "reinforcing arrival programme, so the signed direction "
        "continues. Predicted positive RankIC at 15-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R13B direction (b): persistence x lens confirmation "
        "-- the aggressor-flow (ofi_15s) lens on sustained touch-"
        "concentration extremity."
    ),
    compute=compute,
)
