"""Explore-lane prototype spec (iter-003 R16, family R16B).

quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltns_abs: the R15B-admitted
agree_max-weighted wdi quartet carrier further weighted by
|z_300(large_trade_net_share_60s)| -- conviction-structure double composite
with a NEW trade-behavior lens. NEW carrier x NEW lens pair.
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
    """sign(consensus) x share x agreeing-trio max |z| x |z(block-flow)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sw) & (st != so))
    wdi_odd = ((so == sf) & (so == st) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs()))
        .otherwise(pl.lit(0.0))
    )
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (share * consensus * agree_max * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltns_abs",
    mechanism=(
        "Double composite with a trade-behavior lens on the dissenting "
        "quartet: the R15B-admitted quad_wdi_one_odd_consensus_dur_w_"
        "agree_max_abs (t 18.50 -- one-of-four dissent share among "
        "{resting oir, live ofi_15s, executable touch-conc z-velocity, "
        "deep wdi}, signed by the three-layer consensus, weighted by the "
        "MAX |z_300| of the agreeing trio) further multiplied by "
        "|z_300(large_trade_net_share_60s)|, a NEW trade-behavior lens "
        "column, on a NEW carrier x NEW lens pair. R15B established the "
        "double-composite recipe (weighted carrier x second conditioner) "
        "with retention 1.58-1.68 and OOS stronger than IS; here the "
        "second conditioner leaves the book/spread universe entirely for "
        "the block-flow footprint MAGNITUDE: a conviction-concentrated "
        "1-vs-3 deep-book supermajority coexisting with stretched "
        "institutional-size flow is dissent structure confirmed from the "
        "conviction, structure AND trade-behavior sides at once. "
        "Predicted POSITIVE RankIC at 15-300s; triple-product sparsity "
        "under the |mean IC| >= 0.03 floor and dedup vs the agree_max "
        "parent are the primary death channels. Warm-up null, exact zero "
        "outside one-odd rows."
    ),
    info_set="oir, ofi_15s, wdi, large_trade_net_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(c)/4: agree_max_abs-weighted "
        "dissent carrier x NEW trade-behavior lens, NEW carrier x NEW "
        "lens combination (quad_wdi agree_max x block-flow magnitude)."
    ),
    compute=compute,
)
