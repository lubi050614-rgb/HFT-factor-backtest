"""Explore-lane prototype spec (iter-003 R16, family R16D).

five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs: agree_max_abs
belief weighting ported onto the premiumlevel-LENS five-layer carrier --
the max conviction magnitude among the four AGREEING layers replaces the
unweighted concession-duration form (the R15 law's functional on the lens
carrier admitted at t 23.40 in its spread-z composite).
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
    zg = _z(pl.col("iopv_premium"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sg, sw = zo.sign(), zf.sign(), vc.sign(), zg.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sg) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sg) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sg) & (so == sw) & (st != so))
    gap_odd = ((so == sf) & (so == st) & (so == sw) & (sg != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sg) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | gap_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(gap_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zg.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zg.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zg.abs(), zw.abs()))
        .when(gap_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zg.abs()))
        .otherwise(pl.lit(0.0))
    )
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs",
    mechanism=(
        "Belief-weighting law port onto the premiumlevel-LENS carrier: "
        "the admitted five-layer one-odd consensus duration with "
        "z_300(iopv_premium) as the fifth lens (R14 admission at "
        "+0.1639, t 25.0; its spread-z composite was the t 23.40 R15 "
        "admission) weighted by the MAX conviction magnitude among the "
        "four AGREEING layers -- the agree_max_abs functional the R15 "
        "law established as the winner wherever an explicit dissent "
        "structure exists (double patricide at rho 0.9989/0.9984 on the "
        "velocity-lens carrier, whose agree_max form posted +0.1530, "
        "t 31.0). The touch layer enters the max by migration "
        "extremeness (z-of-z-velocity) per the admitted convention, so "
        "the weight is a belief magnitude, never a raw velocity "
        "magnitude; the premium-LEVEL lens contributes its slow gap-"
        "state magnitude to the agreeing quartet. Where the unweighted "
        "carrier counts concession episodes, the agree_max weight asks "
        "how stretched the quartet's DOMINANT conviction axis is while "
        "the concession unfolds: a supermajority whose agreeing bloc "
        "carries one axis far out on the tail, with the stretched gap "
        "state resident in the quartet, should resolve the lone "
        "dissenter's concession most decisively. Predicted POSITIVE "
        "RankIC at 15-300s in the consensus direction; rows outside a "
        "clean one-odd state carry exact zero; dedup rho against the "
        "unweighted lens parent is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R16D brief direction (3): five_one x premiumlevel "
        "extension -- swap the unweighted lens carrier to agree_max "
        "belief weighting (the R15 winning functional on dissent "
        "carriers)."
    ),
    compute=compute,
)
