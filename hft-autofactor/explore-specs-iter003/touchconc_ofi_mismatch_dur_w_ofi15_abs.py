"""Explore-lane prototype spec (iter-003 R12, family R12D).

touchconc_ofi_mismatch_dur_w_ofi15_abs: flow-magnitude-scaled form of the
admitted touchconc_ofi_mismatch_dur -- the touch-vs-flow sign-mismatch
duration weighted continuously by |z_300(ofi_15s)|, the live order stream's
own conviction, with no discrete cutoff.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mismatch share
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
    """signed mismatch share scaled by |z_300(ofi_15s)|; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)  # executable touch migration (z-velocity)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (vc.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_dur_w_ofi15_abs",
    mechanism=(
        "Flow-magnitude-scaled executable-vs-flow split: the admitted "
        "touchconc_ofi_mismatch_dur duration (touch-concentration z-velocity "
        "sign vs ofi_15s z-sign mismatch share, signed by the touch) "
        "multiplied by |z_300(ofi_15s)|. Where the touch-weighted sibling "
        "scales by the migrating display, this scaling asks whether the "
        "live order stream's own conviction matters: a touch posture held "
        "against an unusually extreme aggressor-flow regime is a costlier, "
        "more informative stand than one held against tepid flow, so "
        "extreme-flow mismatch episodes should dominate the resolution "
        "signal. The duration stays a plain frequency share (champion "
        "w_oir_abs recipe -- row scaling, not the weighted-average ext_dur "
        "reweighting); the value keeps the executable touch sign. "
        "Predicted positive RankIC at 15-900s; an obvious rho-clone risk "
        "against the parent (the weight layer is the mismatch partner) is "
        "the stated falsifier. Warm-up null, never zero-filled."
    ),
    info_set="ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 2: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted "
        "touchconc_ofi_mismatch_dur, weighting by the FLOW leg's extremity "
        "instead of the touch leg's."
    ),
    compute=compute,
)
