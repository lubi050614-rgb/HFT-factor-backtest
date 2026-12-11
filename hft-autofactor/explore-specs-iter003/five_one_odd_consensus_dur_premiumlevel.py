"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_premiumlevel: alternate fifth lens --
z_300(iopv_premium) (gap LEVEL) replaces z_300(iopv_velocity) (gap drift)
in the admitted five-layer one-odd configuration.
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
    """sign(4-layer consensus) x one-odd share, premium LEVEL as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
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
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel",
    mechanism=(
        "Alternative fifth lens -- gap LEVEL: the exact one-of-five "
        "dissent configuration of the admitted five_one_odd_consensus_dur "
        "with z_300(iopv_premium) (the stretched ETF-vs-NAV gap LEVEL) "
        "replacing z_300(iopv_velocity) (gap drift). Flagged "
        "alternative-universe test. Unconditional premium LEVEL died 0/8 "
        "in round 1 (regime break), and R8 showed premium only lives when "
        "flow-conditioned; inside a supermajority configuration the "
        "premium sign never votes ALONE -- it is conditioned by "
        "construction on four other independent views agreeing, which is "
        "the strongest flow/book conditioning available. Tests whether "
        "the cross-market lens contributes through gap DRIFT (parent) or "
        "also through stretched-gap STATE. Predicted POSITIVE RankIC at "
        "15-300s; dedup vs the parent is the primary death channel. "
        "Warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, iopv_premium, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (e): alternative fifth layer -- "
        "iopv_premium z (gap level instead of gap drift) replacing "
        "iopv_velocity z in the five_one universe."
    ),
    compute=compute,
)
