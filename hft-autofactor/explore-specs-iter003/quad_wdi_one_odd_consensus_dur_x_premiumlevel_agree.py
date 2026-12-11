"""Explore-lane prototype spec (iter-003 R15, family R15A).

quad_wdi_one_odd_consensus_dur_x_premiumlevel_agree: PREMIUMLEVEL LENS port --
the four-layer wdi one-odd consensus duration confirmed (gated and belief-
weighted) by the stretched-gap LEVEL z agreeing with the three-layer
consensus direction.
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
    """wdi one-odd consensus duration gated/weighted by premiumlevel lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    zp = _z(pl.col("iopv_premium"), W)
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
    lens = (consensus.sign() == zp.sign()).cast(pl.Float64)
    return part.select((share * consensus * zp.abs() * lens).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_x_premiumlevel_agree",
    mechanism=(
        "Premiumlevel lens on the local-book consensus carrier: the "
        "admitted quad_wdi_one_odd_consensus_dur (trailing-300s share "
        "of rows where EXACTLY ONE of oir, ofi_15s, touch-concentration "
        "z-velocity and wdi z dissents, signed by the three-layer "
        "consensus) gated and belief-weighted by z_300(iopv_premium) "
        "AGREEING with the consensus direction: carrier x |premium "
        "level z| where the stretched cross-market gap leans the same "
        "way as the local supermajority. The wdi consensus carriers "
        "are live but have never been weighted by premium; R14 showed "
        "the premiumlevel lens works inside the five-layer supermajority "
        "(+0.1639, t 25.0) and R8 law says premium only lives flow/"
        "book-conditioned -- here the gap STATE conditions the local "
        "one-odd structure row by row. A lone queue dissenting while "
        "the arbitrage axis itself backs the majority is a dissenter "
        "with nowhere to hide: the concession/continuation regularity "
        "should strengthen. Predicted POSITIVE RankIC at 15-300s in "
        "the consensus direction; rows outside a clean one-odd state "
        "or with a conflicting premium lens carry exact zero; dedup "
        "rho against the unweighted carrier is the primary death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R15A brief direction (d): premiumlevel lens ports -- "
        "premiumlevel as the confirming lens on the "
        "quad_wdi_one_odd_consensus_dur carrier."
    ),
    compute=compute,
)
