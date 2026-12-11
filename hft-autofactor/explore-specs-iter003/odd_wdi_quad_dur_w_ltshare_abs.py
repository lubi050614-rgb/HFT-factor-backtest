"""Explore-lane prototype spec (iter-003 R17, family R17A).

odd_wdi_quad_dur_w_ltshare_abs: the admitted deep-book odd-wdi quartet
duration weighted by |z_300(large_trade_share_60s)| -- the UNSIGNED
participation lens on the iceberg-dissent carrier (the signed-net-share
sibling lens died here in R16B; the participation coordinate is untested).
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
    """sign(odd wdi) x odd-man share x |z_300(large-trade participation)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select((share * sw * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_ltshare_abs",
    mechanism=(
        "Iceberg dissent under a stretched block-PARTICIPATION regime: the "
        "admitted odd_wdi_quad_dur (trailing-300s share of rows where "
        "resting oir, live ofi_15s and touch-conc z-velocity all agree "
        "while the deep 5-level wdi ALONE dissents, signed by the odd "
        "depth direction) weighted by |z_300(large_trade_share_60s)|, the "
        "UNSIGNED fraction of volume consumed by large prints. The signed-"
        "net-share sibling lens (ltns) died on this exact carrier in R16B "
        "(rho 0.957 vs the base, 0.930 vs w_odd_wdi_abs, both library "
        "factors stronger): a DIRECTIONAL footprint weight leans with the "
        "book structure and adds little. The participation coordinate is "
        "the other half of the R16 law 'ltns and ltshare are same-family "
        "but do not eat each other -- signed net flow vs unsigned "
        "participation each carry increment': how MUCH of the tape is "
        "block-size is direction-free and largely orthogonal to the "
        "resting-book configuration, so it can re-scale the iceberg "
        "signal by the institutional-arena intensity without collinear "
        "contamination. Deep lone dissent while large prints dominate "
        "volume is the informed-queue hypothesis under active big-player "
        "participation. Gate: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward; per horizon IS+OOS Newey-West |t| >= "
        "2.0, retention >= 0.5 same sign, |IS mean IC| >= 0.03 and |OOS "
        "mean IC| >= 0.03; panel |Spearman| <= 0.85; pooled dedup "
        "|Spearman| <= 0.85. Predicted POSITIVE RankIC at 15-900s signed "
        "by the odd depth layer; dedup vs the odd_wdi base family (the "
        "mode that killed the ltns sibling) is the primary death channel. "
        "Warm-up null, exact zero outside odd-man rows."
    ),
    info_set="oir, ofi_15s, wdi, large_trade_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R17A brief direction 1: port the R16 trade-behavior "
        "lenses onto the odd_wdi quartet carrier; the ltns weight is "
        "dead here, so the untested unsigned participation (ltshare) "
        "magnitude is the remaining lens."
    ),
    compute=compute,
)
