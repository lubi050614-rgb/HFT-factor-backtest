"""Explore-lane prototype spec (iter-003 R16, family R16B).

five_one_odd_consensus_dur_ltnetshare: alternate fifth lens -- z_300 of
large_trade_net_share_60s (signed block-flow footprint layer) replaces
z_300(iopv_velocity) in the admitted five-layer one-odd configuration.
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
    """sign(4-layer consensus) x one-odd share, block-flow as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sl, sw = zo.sign(), zf.sign(), vc.sign(), zl.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sl) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sl) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sl) & (so == sw) & (st != so))
    blk_odd = ((so == sf) & (so == st) & (so == sw) & (sl != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sl) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | blk_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(blk_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_ltnetshare",
    mechanism=(
        "Alternative fifth lens -- signed block-flow footprint: the exact "
        "one-of-five-dissent configuration of the admitted "
        "five_one_odd_consensus_dur with z_300(large_trade_net_share_60s) "
        "replacing z_300(iopv_velocity). large_trade_net_share is the "
        "SIGNED net share of the largest ~10% of trades: unlike "
        "trade_imbalance_60s, which aggregates ALL aggressive flow, this "
        "column isolates BLOCK-size prints only -- the institutional "
        "footprint with a direction. R15B proved the fifth-lens-swap "
        "universe is far from saturated: trade_imbalance (t 33.47), "
        "avg_trade_size (+0.1662) and rv_300s (+0.1631) all entered the "
        "library on this exact carrier. A 4-vs-1 where ONLY the "
        "block-flow lens dissents is the large-order-decoupling state: "
        "block prints leaning against four agreeing book/flow views is "
        "the informed-placement signature no book lens can express. "
        "Predicted POSITIVE RankIC at 15-300s; dedup vs the parent and "
        "the tradeimb sibling is the primary death channel. Warm-up "
        "null, exact zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, large_trade_net_share_60s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 1: NEW fifth-layer lens columns -- "
        "z_300(large_trade_net_share_60s) (signed block-flow footprint) "
        "as the dissenting/agreeing fifth layer, continuing the R15B "
        "trade-behavior lens mine."
    ),
    compute=compute,
)
