"""Explore-lane prototype spec (iter-003 R17, family R17D).

odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs: agree_max x trade-lens double
weighting on the deep odd-man carrier -- agree_max weighting of the agreeing
visible trio further multiplied by |z_300(large_trade_net_share_60s)|, the
R16 champion trade lens stacked on the dissent carrier's winning belief axis.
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
    """sign(odd wdi) x agreeing-trio max |z| x odd share x |z(block-flow)|."""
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
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (share * sw * agree_ext * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs",
    mechanism=(
        "Agree_max x trade-lens double weighting on the deep odd-man "
        "carrier: the odd_wdi dissent duration (trailing-300s share of "
        "rows where resting oir, live ofi_15s and executable touch-conc "
        "z-velocity all agree while deep wdi ALONE dissents, signed by "
        "the odd depth layer) weighted by the MAX |z_300| of the "
        "agreeing visible trio AND further multiplied by "
        "|z_300(large_trade_net_share_60s)|. The R16 law made the "
        "weighting hierarchy CARRIER-DEPENDENT: on dissent quad carriers "
        "agree_max still beats every lens (wdi_fbi patricide rho 0.9160, "
        "five_one_odd premiumlevel patricide rho 0.9900), while on the "
        "xwin-persist consensus carrier the ltns trade lens beat "
        "agree_max itself (t +34.55, rho 0.9979 kill). The untested "
        "combination the round brief names is stacking the two winner "
        "axes at once on a dissent carrier: iceberg-scale lone depth "
        "dissent whose opposing visible trio is conviction-concentrated "
        "AND whose backdrop carries a stretched signed block-flow "
        "footprint is deep informed placement being PAID for in "
        "institutional prints right now -- the continuation read gains "
        "an executed-flow validation axis the pure book construction "
        "cannot see. Predicted POSITIVE RankIC signed by the odd wdi at "
        "15-900s; warm-up null, exact zero outside odd rows; "
        "double-product sparsity under the |mean IC| >= 0.03 floor and "
        "pooled |Spearman| <= 0.85 dedup vs the live spreadz double-"
        "belief sibling and the w_odd_wdi lineage holder are the primary "
        "death channels."
    ),
    info_set=(
        "oir, ofi_15s, wdi, large_trade_net_share_60s, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 1: agree_max x trade-lens double "
        "weighting on dissent carriers -- the two R16 winner dimensions "
        "stacked on the odd_wdi quartet whose agree_max x spreadz "
        "composite already coexists independently in the library."
    ),
    compute=compute,
)
