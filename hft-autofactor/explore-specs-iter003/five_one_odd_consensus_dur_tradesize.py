"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_dur_tradesize: alternate fifth lens -- z_300 of
avg_trade_size_60s (institutional-footprint layer) replaces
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
    """sign(4-layer consensus) x one-odd share, trade-size as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    za = _z(pl.col("avg_trade_size_60s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sa, sw = zo.sign(), zf.sign(), vc.sign(), za.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sa) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sa) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sa) & (so == sw) & (st != so))
    siz_odd = ((so == sf) & (so == st) & (so == sw) & (sa != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sa) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | siz_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(siz_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_tradesize",
    mechanism=(
        "Alternative fifth lens -- institutional footprint: the exact "
        "one-of-five-dissent configuration of the admitted "
        "five_one_odd_consensus_dur with z_300(avg_trade_size_60s) "
        "replacing z_300(iopv_velocity). avg_trade_size is a REGIME "
        "lens, not a directional one: its z-sign marks whether prints "
        "are currently LARGER or SMALLER than their own trailing-300s "
        "norm, a proxy for block/institutional participation rather "
        "than direction. Plugging a regime vote into the fifth slot "
        "tests the universe question from the other side: does the "
        "supermajority aggregate survive when one of its five votes is "
        "a participation state instead of a directional view? Elevated "
        "average trade size aligned with four agreeing directional "
        "lenses is large-order flow CONFIRMING the consensus; the "
        "one-odd state then isolates episodes where the institutional "
        "footprint alone is out of step with the directional book. R14 "
        "proved the fifth-lens-swap universe is live (bookslope and "
        "premiumlevel admitted). Predicted POSITIVE RankIC at 15-300s "
        "if the participation state adds; dedup vs the parent is the "
        "primary death channel. Warm-up null, exact zero outside "
        "one-odd rows."
    ),
    info_set="oir, ofi_15s, avg_trade_size_60s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (c): alternative-fifth-layer "
        "universe -- z_300(avg_trade_size_60s) as the dissenting/"
        "agreeing fifth layer of the five_one carrier."
    ),
    compute=compute,
)
