"""Explore-lane prototype spec (iter-003 R17, family R17A).

touchconc_zext_ofi_agree_dur_ltshare_gate: the admitted ofi-agree touch-
concentration extremity duration carrier gated by the CURRENT large-trade
participation regime -- emitted only while z_300(large_trade_share_60s)
>= 1.0. Lens-as-gate form, NEW carrier x NEW lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold
LGATE = 1.0  # one-sided z_300(large_trade_share_60s) regime threshold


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
    """sign(touch z) x confirmed-extreme share x 1[ltshare z >= 1.0 now]."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    bigpart_now = (zl >= LGATE).cast(pl.Float64)
    return part.select((share * zc.sign() * bigpart_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_ltshare_gate",
    mechanism=(
        "Flow-validated extremity during a block-PARTICIPATION regime: the "
        "admitted touchconc_zext_ofi_agree_dur (trailing-300s share of "
        "rows with |z_300(touch-concentration asymmetry)| >= 1.5 AND "
        "z_300(ofi_15s) sharing the extremity's sign, signed by the "
        "extremity direction) emitted ONLY while z_300(large_trade_share_"
        "60s) >= 1.0 right now -- the fraction of volume consumed by "
        "large prints stretched at least 1sigma above its own trailing "
        "norm; rows outside the participation regime are exactly zero. "
        "Lens-as-GATE ported to a never-gated carrier, with the UNSIGNED "
        "participation lens: unlike the ltns gate (block-flow intensity, "
        "either direction), this gate isolates the regime where large "
        "prints DOMINATE volume regardless of net lean -- the "
        "institutional-presence state. Sustained aggressor-validated "
        "touch extremity that builds exactly while large-print "
        "participation is elevated is the footprint being constructed "
        "inside the big-order arena; extremity on a retail-dominated tape "
        "is display without that confirmation. The two touchconc gates "
        "test the R16 law (ltns vs ltshare carry distinct information) "
        "in gate form. Gate criteria: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward; per horizon IS+OOS NW |t| >= "
        "2.0, retention >= 0.5 same sign, |mean IC| >= 0.03 IS and OOS; "
        "panel |Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. "
        "Predicted POSITIVE RankIC at 15-900s; gate sparsity under the "
        "floor and dedup vs the ungated parent are the death channels. "
        "Warm-up null, exact zero outside participation-regime rows."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, large_trade_share_60s",
    inspiration=(
        "iter-003 R17A brief direction 6: lens-as-gate extension -- "
        "ltshare regime gate on the touchconc ofi-agree carrier, a NEW "
        "carrier x NEW lens-form pair."
    ),
    compute=compute,
)
