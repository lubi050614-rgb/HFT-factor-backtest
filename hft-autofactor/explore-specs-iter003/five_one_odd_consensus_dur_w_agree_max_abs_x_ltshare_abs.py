"""Explore-lane prototype spec (iter-003 R17, family R17D).

five_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs: agree_max-weighted
five-layer one-odd consensus duration further multiplied by
|z_300(large_trade_share_60s)| -- belief functional x unsigned participation
regime double weighting on the supermajority dissent carrier.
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
    """sign(consensus) x max |z| of agreeing quartet x share x |z(ltshare)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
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
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        (share * consensus * agree_max * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs",
    mechanism=(
        "Belief functional x participation-regime double weighting on the "
        "supermajority dissent carrier: the admitted five_one_odd_"
        "consensus_dur_w_agree_max_abs (five-layer one-odd consensus "
        "duration weighted by the MAX |z_300| of the four agreeing "
        "layers) further multiplied by |z_300(large_trade_share_60s)|. "
        "large_trade_share is UNSIGNED participation intensity -- the "
        "fraction of volume consumed by large prints stretched-vs-"
        "compressed against its own trailing-300s norm -- and was one of "
        "R16's two independent trade-lens winners (ltns and ltshare do "
        "not swallow each other: signed net flow vs unsigned "
        "participation each carry increment). Stacking the two R16 "
        "winner dimensions -- agree_max belief on the dissent structure "
        "and the participation lens as second conditioner -- isolates "
        "supermajority concession episodes unfolding while large-print "
        "participation itself is stretched: the lone dissenter concedes "
        "under a conviction-concentrated quartet AND a block-heavy tape, "
        "the backdrop where resolution should be most decisive. "
        "Predicted POSITIVE RankIC at 15-300s in the consensus "
        "direction; warm-up null, exact zero outside one-odd rows; "
        "triple-product sparsity under the |mean IC| >= 0.03 floor and "
        "pooled |Spearman| <= 0.85 dedup vs the agree_max parent and "
        "the ltshare fifth-lens sibling are the primary death channels."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, wdi, large_trade_share_60s, "
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 1: agree_max x trade-lens double "
        "weighting on dissent carriers -- stacking R16's two independent "
        "winner dimensions on the five_one_odd supermajority carrier."
    ),
    compute=compute,
)
