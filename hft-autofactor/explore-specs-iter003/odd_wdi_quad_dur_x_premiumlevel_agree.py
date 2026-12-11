"""Explore-lane prototype spec (iter-003 R15, family R15A).

odd_wdi_quad_dur_x_premiumlevel_agree: PREMIUMLEVEL LENS port -- the odd-depth
carrier (oir, ofi, touchconc all agree while wdi alone dissents, signed by
the odd depth) confirmed and belief-weighted by the stretched-gap LEVEL z
agreeing with the odd depth direction.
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
    """odd-wdi share x sign(odd) gated/weighted by premiumlevel lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    zp = _z(pl.col("iopv_premium"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    lens = (sw == zp.sign()).cast(pl.Float64)
    return part.select((share * sw * zp.abs() * lens).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_x_premiumlevel_agree",
    mechanism=(
        "Premiumlevel lens on the odd-depth dissenter carrier: the "
        "admitted odd_wdi_quad_dur (trailing-300s share of rows where "
        "oir, ofi_15s and touch-concentration z-velocity all agree "
        "while the 5-level depth imbalance wdi ALONE dissents, signed "
        "by the odd depth direction) gated and belief-weighted by "
        "z_300(iopv_premium) AGREEING with the odd depth: carrier x "
        "|premium level z| where the stretched cross-market gap leans "
        "the same way as the lone deep dissenter. The odd-cell "
        "regularity across rounds 11-14 is that committed lone dissent "
        "continues in ITS OWN direction (the odd_wdi belief-weighted "
        "sibling hit +0.2064, the R14 IC high); when the arbitrage "
        "axis itself also leans with the lone depth, the dissent is no "
        "longer a local anomaly but a cross-market-confirmed iceberg -- "
        "quiet informed placement below the surface that the visible "
        "consensus must eventually concede. The wdi consensus carriers "
        "are live but never premium-weighted, and R8 law keeps premium "
        "alive only when book/flow-conditioned -- here the gap STATE "
        "conditions the odd-depth structure row by row. Predicted "
        "POSITIVE RankIC at 15-300s in the odd depth direction; rows "
        "with a conflicting premium lens carry exact zero; dedup rho "
        "against the unweighted odd_wdi carrier and the belief-weighted "
        "sibling is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R15A brief direction (d): premiumlevel lens ports -- "
        "premiumlevel as the confirming lens on the odd_wdi_quad_dur "
        "carrier."
    ),
    compute=compute,
)
