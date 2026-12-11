"""Explore-lane prototype spec (iter-003 R16, family R16D).

odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs: double-belief composite on
the deep odd-man carrier -- agree_max weighting of the agreeing visible trio
further multiplied by |z_300(quoted_spread_ticks)| (conviction-concentration
x liquidity-state rarity, signed by the odd depth layer).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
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
    """sign(odd wdi) x agreeing-trio max |z| x odd share x |spread z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs())
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * sw * agree_ext * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs",
    mechanism=(
        "Double-belief composite on the deep odd-man carrier: the "
        "odd_wdi dissent duration (trailing-300s share of rows where "
        "resting oir, live ofi_15s and executable touch-conc z-velocity "
        "all agree while deep wdi ALONE dissents, signed by the odd "
        "depth layer) weighted by the MAX |z_300| of the agreeing "
        "visible trio AND further multiplied by "
        "|z_300(quoted_spread_ticks)| -- composing the two belief axes "
        "the R15 law left separate on this carrier: conviction-"
        "concentration of the OPPOSING visible bloc (agree_max, the "
        "functional that wins wherever a dissent structure exists) and "
        "liquidity-state rarity (spread-z, the only live weighting "
        "axis, ret 1.16-1.84 across the R14/R15 composites). The "
        "revealed odd-cell regularity is that committed lone dissent "
        "continues in ITS OWN direction (the minority-conviction "
        "sibling hit +0.2064, the R14 IC champion): iceberg-scale deep "
        "dissent facing a conviction-concentrated visible consensus "
        "UNDER a non-routine spread backdrop is the most decisive "
        "absorption environment the continuation can resolve. Predicted "
        "POSITIVE RankIC signed by the odd wdi at 15-900s; warm-up "
        "null, exact zero outside odd rows; double-product sparsity "
        "under the |mean IC| >= 0.03 floor is the primary death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, quoted_spread_ticks, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R16D brief direction (4.5): agree_max_abs ports to "
        "the remaining carriers -- odd_wdi quad agree_max x spreadz "
        "double-belief form on the carrier whose conviction-weighted "
        "sibling was the R14 IC champion (+0.2064)."
    ),
    compute=compute,
)
