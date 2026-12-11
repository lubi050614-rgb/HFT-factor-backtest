"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_dur_w_agree_max_abs_x_spreadz_abs: double composite on
the WINNING weighting -- the R14-admitted agree_max_abs-weighted five-layer
supermajority further multiplied by |z_300(quoted_spread_ticks)|.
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
    """share x consensus x agreeing-max |z| x |z_300(spread)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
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
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zp.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zp.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zp.abs(), zw.abs()))
        .when(iop_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zp.abs()))
        .otherwise(pl.lit(0.0))
    )
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * consensus * agree_max * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_agree_max_abs_x_spreadz_abs",
    mechanism=(
        "Double composite on the WINNING weighting: the R14-admitted "
        "five_one_odd_consensus_dur_w_agree_max_abs (+0.1530, t 31.0 -- "
        "the belief-weighting winner on the five-layer supermajority "
        "carrier, which patricided its unweighted parent) further "
        "multiplied by |z_300(quoted_spread_ticks)|. The mean-weighted "
        "double composite (consensus_mean_abs x spreadz) survived its "
        "parent's death in R14 (+0.1297, ret 1.54), so the composite "
        "RECIPE is carrier-weighting agnostic; this tests whether it "
        "composes with the max-functional weighting that WON on this "
        "carrier. A conviction-concentrated four-view supermajority "
        "holding under a non-routine spread backdrop is commitment from "
        "the belief, conviction-structure AND liquidity sides at once. "
        "Predicted POSITIVE RankIC at 15-300s; triple-product sparsity "
        "under the |mean IC| >= 0.03 floor is the primary death channel. "
        "Warm-up null, exact zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, quoted_spread_ticks, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (a): AGREE_MAX_ABS second "
        "generation -- compose the winning agree_max_abs weighting with "
        "spread-z (the consensus_mean_abs x spreadz composite survived "
        "its parent's death; test the double composite on the winning "
        "weighting)."
    ),
    compute=compute,
)
