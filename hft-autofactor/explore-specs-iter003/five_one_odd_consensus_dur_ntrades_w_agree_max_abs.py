"""Explore-lane prototype spec (iter-003 R17, family R17D).

five_one_odd_consensus_dur_ntrades_w_agree_max_abs: the R16B-admitted
trade-count-tempo fifth-lens carrier belief-weighted by agree_max -- the
R16D patricide recipe ported to the tempo-lens carrier.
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
    zn = _z(pl.col("n_trades_60s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sn, sw = zo.sign(), zf.sign(), vc.sign(), zn.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sn) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sn) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sn) & (so == sw) & (st != so))
    ntr_odd = ((so == sf) & (so == st) & (so == sw) & (sn != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sn) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | ntr_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(ntr_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zn.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zn.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zn.abs(), zw.abs()))
        .when(ntr_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zn.abs()))
        .otherwise(pl.lit(0.0))
    )
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_ntrades_w_agree_max_abs",
    mechanism=(
        "Belief-weighting law port onto the tempo-LENS carrier: the "
        "R16B-admitted five_one_odd_consensus_dur_ntrades (five-layer "
        "one-odd consensus duration with z_300(n_trades_60s) as the "
        "fifth lens, +0.1672 at admission) weighted by the MAX "
        "conviction magnitude among the four AGREEING layers -- the "
        "agree_max_abs functional the R15 law established as the winner "
        "wherever an explicit dissent structure exists, and the exact "
        "recipe whose premiumlevel-lens port patricided its parent at "
        "rho 0.9900 in R16D. The touch layer enters the max by "
        "migration extremeness (z-of-z-velocity) per the admitted "
        "convention; the trade-count tempo lens contributes its "
        "activity-stretch magnitude to the agreeing quartet when it is "
        "NOT the odd one. n_trades is a pure ACTIVITY regime: print "
        "flurry vs tape quiet, stretched against its own trailing-300s "
        "norm. A conviction-concentrated quartet resolving the lone "
        "dissenter while print tempo itself sits out on its tail is "
        "consensus working through an active-tape regime -- the fifth-"
        "vote-swap round-2 hypothesis that the belief functional "
        "dominates the lensed carrier regardless of which R16B lens "
        "won the fifth slot. Predicted POSITIVE RankIC at 15-300s in "
        "the consensus direction; rows outside a clean one-odd state "
        "carry exact zero; dedup rho against the unweighted lens parent "
        "is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, n_trades_60s, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 2: fifth-vote-swap round 2 -- "
        "agree_max belief weighting of the R16B lensed five_one_odd "
        "carriers (tempo-lens member of the admitted R16B trio)."
    ),
    compute=compute,
)
