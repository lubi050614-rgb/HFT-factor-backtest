"""Explore-lane prototype spec (iter-003 R18, family R18D).

five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_spreadz_abs: the
R16D agree_max-weighted premiumlevel-lens carrier (+0.1709) crossed with the
ret-enhancement axis -- |z_300(quoted_spread_ticks)| on the belief-weighted
supermajority concession carrier.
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
    """sign(consensus) x max |z| of agreeing quartet x share x |spread z|."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((share * consensus * agree_max * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_spreadz_abs",
    mechanism=(
        "Ret-enhancement axis on the belief-weighted premium-lens "
        "carrier: the admitted five_one_odd_consensus_dur_premiumlevel_"
        "w_agree_max_abs (R16D agree_max patricide at rho 0.9900, "
        "+0.1709 at admission) multiplied by |z_300(quoted_spread_"
        "ticks)|. Spread-z is the ONE weighting axis that keeps "
        "strengthening OOS across rounds (retention 1.16-1.84 on the "
        "composite families; the UNweighted premiumlevel x spreadz "
        "sibling was itself the R15 admission at t 23.40) -- this spec "
        "stacks the R16 belief functional and the ret axis at once: a "
        "supermajority whose agreeing quartet carries a dominant "
        "conviction axis stretched far out on its tail, with the slow "
        "premium-gap state resident in the quartet, resolving its lone "
        "dissenter WHILE quoting costs are themselves non-routine is "
        "concession paid for under stressed market-making -- the "
        "backdrop where resolution is most decisive and most expensive "
        "to oppose. The weighted-vs-unweighted spreadz pair tests "
        "whether belief-weighting adds retention on top of the ret "
        "axis, the exact composition that crowned the R14/R15 "
        "composite lineages. Split: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. Criteria: RankIC-primary: "
        "per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same "
        "sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel "
        "|Spearman|<=0.85; pooled dedup |Spearman|<=0.85. Predicted "
        "POSITIVE RankIC at 15-300s; exact zero outside one-odd rows; "
        "dedup vs the R15 unweighted spreadz sibling and the agree_max "
        "parent is the primary death channel (replacement range: the "
        "variant must beat both or stand independent). Warm-up null."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, quoted_spread_ticks, "
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R18D brief direction 3: the premiumlevel-lens "
        "carrier's agree_max double -- cross the R16D belief-weighted "
        "carrier with the spread-z ret-enhancement axis."
    ),
    compute=compute,
)
