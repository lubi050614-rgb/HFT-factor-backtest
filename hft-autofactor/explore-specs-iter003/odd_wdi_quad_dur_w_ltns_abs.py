"""Explore-lane prototype spec (iter-003 R16, family R16B).

odd_wdi_quad_dur_w_ltns_abs: the admitted deep-book odd-wdi quartet duration
weighted by |z_300(large_trade_net_share_60s)| -- iceberg dissent under an
extreme block-flow footprint regime. NEW carrier x NEW lens pair.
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
    """sign(odd wdi) x odd-man share x |z_300(block-flow net share)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((share * sw * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_ltns_abs",
    mechanism=(
        "Iceberg dissent under an extreme block-flow footprint: the "
        "admitted odd_wdi_quad_dur (trailing-300s share of rows where "
        "resting oir, live ofi_15s and touch-conc z-velocity all agree "
        "while the deep 5-level wdi ALONE dissents, signed by the odd "
        "depth direction) weighted by |z_300(large_trade_net_share_60s)| "
        "-- a NEW carrier x NEW lens pair. The MAGNITUDE of the signed "
        "block-flow share measures how hard institutional-size prints "
        "are leaning EITHER way right now. Deep-queue lone dissent "
        "coexisting with a stretched block-flow footprint is the iceberg "
        "hypothesis with footprint confirmation: big prints are active "
        "somewhere while the visible 5-level queue quietly holds against "
        "the local consensus -- the informed-placement reading of the "
        "odd cell, weighted by how intense the large-order arena is. "
        "R15B proved trade-behavior magnitudes are live belief weights "
        "(agree_max/spreadz patricides); this ports the axis to the "
        "quartet dissenter carrier. Predicted POSITIVE RankIC at 15-900s "
        "signed by the odd depth layer; dedup vs the carrier parent is "
        "the primary death channel. Warm-up null, exact zero outside "
        "odd-man rows."
    ),
    info_set="oir, ofi_15s, wdi, large_trade_net_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(a)/4: belief weighting of the "
        "proven odd_wdi quartet carrier by |z| of a NEW trade-behavior "
        "lens column, NEW carrier x NEW lens combination."
    ),
    compute=compute,
)
