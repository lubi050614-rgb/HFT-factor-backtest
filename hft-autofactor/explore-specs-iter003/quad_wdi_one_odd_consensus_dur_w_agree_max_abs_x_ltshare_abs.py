"""Explore-lane prototype spec (iter-003 R17, family R17D).

quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs: the live
agree_max-weighted wdi quartet carrier further weighted by
|z_300(large_trade_share_60s)| -- the UNSIGNED participation lens where the
R16 signed-net-flow (ltns) double composite collapsed into the parent.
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
    """sign(consensus) x share x agreeing-trio max |z| x |z(participation)|."""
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
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        (share * consensus * agree_max * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs",
    mechanism=(
        "Unsigned-participation lens second weighting on the dissenting "
        "quartet: the live quad_wdi_one_odd_consensus_dur_w_agree_max_"
        "abs (one-of-four dissent share among {resting oir, live "
        "ofi_15s, executable touch-conc z-velocity, deep wdi}, signed by "
        "the three-layer consensus, weighted by the MAX |z_300| of the "
        "agreeing trio) multiplied by |z_300(large_trade_share_60s)|. "
        "The signed-net-flow (ltns) version of exactly this double "
        "composite collapsed into the agree_max parent in R16 (rho "
        "0.9913 kill) -- the ltns magnitude weight added no rank "
        "information on this carrier. ltshare is ltns's UNSIGNED "
        "participation cousin the R16 law established as an independent "
        "lens (the two do not swallow each other): participation "
        "INTENSITY rather than signed block direction. This spec tests "
        "whether the R16 collapse was lens-specific (signed net flow "
        "already implicit in the oir/ofi legs of the trio) or generic "
        "to any second magnitude weight on this carrier -- a conviction-"
        "concentrated 1-vs-3 deep-book supermajority persisting while "
        "large-print participation is stretched is dissent structure "
        "holding under institutional ATTENTION, not just under a signed "
        "flow footprint. Predicted POSITIVE RankIC at 15-300s; triple-"
        "product sparsity under the |mean IC| >= 0.03 floor and pooled "
        "|Spearman| <= 0.85 dedup vs the agree_max parent (the channel "
        "that killed the ltns sibling) is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, large_trade_share_60s, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 1: quad_wdi_one_odd series x "
        "agree_max x ltshare -- the lens not yet tried on this double "
        "weighting after the ltns version's R16 dedup collapse."
    ),
    compute=compute,
)
