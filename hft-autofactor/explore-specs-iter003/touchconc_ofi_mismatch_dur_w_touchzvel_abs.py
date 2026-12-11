"""Explore-lane prototype spec (iter-003 R12, family R12D).

touchconc_ofi_mismatch_dur_w_touchzvel_abs: conviction-scaled form of the
admitted touchconc_ofi_mismatch_dur -- the touch-vs-flow sign-mismatch
duration weighted continuously by |z_300| of the touch-concentration
z-velocity itself (extremeness of the executable migration during the
split), with no discrete cutoff.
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
    """signed mismatch share scaled by |z_300(touch zvel)|; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)  # executable touch migration (z-velocity)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (vc.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    wt = _z(vc, W).abs()  # extremeness of the migration itself
    return part.select((share * vc.sign() * wt).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_dur_w_touchzvel_abs",
    mechanism=(
        "Conviction-scaled executable-vs-flow split: the admitted "
        "touchconc_ofi_mismatch_dur duration (trailing-300s share of rows "
        "where the touch-concentration 15s z-velocity sign and the ofi_15s "
        "z-sign disagree, signed by the touch) multiplied by |z_300 of the "
        "touch-concentration z-velocity itself|, with no discrete cutoff. "
        "The claim is the parent's -- a sustained touch migration unfed by "
        "live order flow resolves in the executable touch's direction -- "
        "but the resolution conviction should scale with how extreme the "
        "migration is during the split: mild drift-against-flow episodes "
        "keep small weight, violent queue migrations dominate. This is the "
        "champion w_oir_abs recipe (row scaling; the duration stays a "
        "plain frequency share), distinct from the admitted squared-max "
        "weighted-AVERAGE sibling touchconc_ofi_mismatch_ext_dur because "
        "the share itself is not reweighted. Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 1: port the round-11 w_oir_abs "
        "magnitude-weighting recipe (oir_fbi_zvel_mismatch_dur_w_oir_abs, "
        "+0.1548 at 15s beating its +0.1187 parent) onto the admitted "
        "touchconc_ofi_mismatch_dur (+0.1179), weighting by the migrating "
        "touch layer's own extremeness."
    ),
    compute=compute,
)
