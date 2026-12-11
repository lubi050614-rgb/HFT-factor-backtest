"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_w_consensus_mean_abs_x_spreadz_abs: double
conviction on the five-layer carrier -- the conviction-weighted five_one
(mean |z| of the four agreeing layers) further multiplied by
|z_300(quoted_spread_ticks)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """share x consensus x mean agreeing |z| x |z_300(spread)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    mag_sum = zo.abs() + zf.abs() + vc.abs() + zp.abs() + zw.abs()
    odd_mag = (
        pl.when(oir_odd).then(zo.abs())
        .when(ofi_odd).then(zf.abs())
        .when(tou_odd).then(vc.abs())
        .when(iop_odd).then(zp.abs())
        .when(wdi_odd).then(zw.abs())
        .otherwise(pl.lit(0.0))
    )
    consensus_mag = (mag_sum - odd_mag) / 4.0
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * consensus * consensus_mag * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_consensus_mean_abs_x_spreadz_abs",
    mechanism=(
        "Double conviction on the five-layer carrier: the "
        "conviction-weighted five_one (one-odd share signed by the "
        "four-layer consensus, scaled by the mean |z_300| of the four "
        "AGREEING layers) further multiplied by "
        "|z_300(quoted_spread_ticks)| -- belief-magnitude weighting "
        "composed with liquidity-state weighting on the richest carrier. "
        "This is the maximally-differentiated cell of the R14C grid: a "
        "stretched four-view consensus holding together under a non-"
        "routine spread backdrop is commitment from both the belief and "
        "the liquidity side at once. Coverage is low, so per-row "
        "conviction must carry it under the |mean IC| >= 0.03 floor. "
        "Predicted POSITIVE RankIC at 15-300s; sparsity is the primary "
        "death channel. Warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, quoted_spread_ticks, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (f): consensus x spread-z on the "
        "WEIGHTED five_one -- belief conviction and spread-state "
        "conviction composed."
    ),
    compute=compute,
)
