"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_w_agree_max_abs: the admitted five-layer
single-dissent consensus duration weighted by the MAX conviction magnitude
among the four AGREEING layers (max-functional dual of the mean recipe).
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
    """sign(consensus) x max |z| of agreeing quartet x one-odd share."""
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
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_agree_max_abs",
    mechanism=(
        "Conviction-concentrated five-layer supermajority: the admitted "
        "five_one_odd_consensus_dur (15s +0.1474, t 28.0) weighted by the "
        "MAX conviction magnitude among the four AGREEING layers -- the "
        "max-functional dual of the w_consensus_mean_abs patricide recipe. "
        "The touch layer is measured by the extremeness of its migration "
        "(z-of-z-velocity), following the admitted "
        "triple_odd_ofi_dur_w_agree_max_abs convention, so the weight is a "
        "belief magnitude, never a raw velocity magnitude. Where the mean "
        "weight rewards BREADTH of agreement strength across all four "
        "views, the max weight rewards a single DOMINANT conviction axis "
        "stretched far out on the tail with the others tagging along; the "
        "two functionals isolate different commitment structures of the "
        "same supermajority state. Predicted POSITIVE RankIC at 15-900s; "
        "warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (a-iii): five_one weighting by the "
        "max |z| of the agreeing four layers (conviction-concentration "
        "dual of the mean-agreeing recipe)."
    ),
    compute=compute,
)
