"""Explore-lane prototype spec (iter-003 R15, family R15A).

odd_wdi_quad_dur_x_premiumlevel_div: PREMIUMLEVEL LENS port, contrast cell --
the odd-depth carrier where the stretched-gap LEVEL z sides WITH the visible
three-layer majority AGAINST the lone depth (premium divides from the odd
layer).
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
    """odd-wdi share x sign(odd) gated/weighted by premium DISagreeing."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    zp = _z(pl.col("iopv_premium"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    lens = (sw != zp.sign()).cast(pl.Float64)
    return part.select((share * sw * zp.abs() * lens).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_x_premiumlevel_div",
    mechanism=(
        "Premiumlevel contrast lens on the odd-depth dissenter carrier: "
        "the admitted odd_wdi_quad_dur (trailing-300s share of rows "
        "where oir, ofi_15s and touch-concentration z-velocity all "
        "agree while wdi ALONE dissents, signed by the odd depth "
        "direction) gated and belief-weighted by z_300(iopv_premium) "
        "pointing the OPPOSITE way to the odd depth -- the stretched "
        "cross-market gap sides with the visible three-layer majority. "
        "This partitions the odd rows complementarily to the agree "
        "sibling: here the lone deep queue is isolated twice over, "
        "against both the local visible consensus AND the arbitrage "
        "axis, which is the configuration of an oversized stale wall "
        "with no cross-market cover rather than quiet informed "
        "placement -- such a dissenter is the one that must concede "
        "fast, so price should continue AGAINST the odd depth "
        "direction. Predicted NEGATIVE RankIC at 15-300s when signed "
        "by the odd depth (i.e. continuation with the premium-backed "
        "majority); rows where the premium lens agrees with the odd "
        "depth carry exact zero; dedup rho against the unweighted "
        "carrier and sign-flip confusion vs the agree sibling are the "
        "primary death channels."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R15A brief direction (d): premiumlevel lens ports -- "
        "premiumlevel contrast lens on the odd_wdi_quad_dur carrier, "
        "complementary partition to the agree cell."
    ),
    compute=compute,
)
