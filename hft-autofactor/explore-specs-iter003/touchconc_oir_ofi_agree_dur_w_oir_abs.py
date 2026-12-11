"""Explore-lane prototype spec (iter-003 R12, family R12D).

touchconc_oir_ofi_agree_dur_w_oir_abs: conviction-scaled form of the admitted
touchconc_oir_ofi_agree_dur -- the sustained three-layer full-alignment
duration weighted continuously by |z_300(oir)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND agreement share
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
    """sign(touch vel) x |z_300(oir)| x full-alignment share; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((vc.sign() == zo.sign()) & (vc.sign() == zf.sign())).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_oir_ofi_agree_dur_w_oir_abs",
    mechanism=(
        "Conviction-scaled sustained full alignment: the admitted "
        "touchconc_oir_ofi_agree_dur (live on all 5 horizons, +0.0923) -- "
        "trailing-300s share of rows where the touch-concentration 15s "
        "z-velocity sign agrees with BOTH the oir z-sign and the ofi_15s "
        "z-sign, signed by the touch -- multiplied by |z_300(oir)|. The "
        "parent's claim is that minutes of three-layer alignment are "
        "structural: stacked interest keeps pushing the same way; the "
        "weighting adds that alignment inside an EXTREME resting-quote "
        "regime is the committed version -- quoting intent is not merely "
        "leaning with flow and touch but stretched, so continuation "
        "conviction scales with the book-regime extremity. Duration stays "
        "a plain frequency share (champion w_oir_abs recipe, row scaling). "
        "Predicted positive RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R12D brief direction 6: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted 5/5-horizon "
        "touchconc_oir_ofi_agree_dur, weighting by the book-regime "
        "extremity."
    ),
    compute=compute,
)
