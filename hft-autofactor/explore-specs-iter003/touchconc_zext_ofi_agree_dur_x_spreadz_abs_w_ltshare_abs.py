"""Explore-lane prototype spec (iter-003 R17, family R17A).

touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltshare_abs: spread-z x
participation-lens DOUBLE conditioning on the ofi-agree touch-concentration
extremity duration carrier -- the ret>1 spreadz-composite recipe ported to
a carrier with no spread-z form in the library.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign x ofi-confirmed extreme share x |spread z| x |ltshare z|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        (share * zc.sign() * zsp.abs() * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltshare_abs",
    mechanism=(
        "Spread-z x participation-lens double conditioning: the admitted "
        "touchconc_zext_ofi_agree_dur (trailing-300s share of rows with "
        "|z_300(touch-concentration asymmetry)| >= 1.5 AND z_300(ofi_15s) "
        "sharing the extremity's sign, signed by the extremity direction) "
        "multiplied by BOTH |z_300(quoted_spread_ticks)| and |z_300("
        "large_trade_share_60s)|. This carrier has NO spread-z form in "
        "the library -- the composite debuts here, so there is no "
        "spreadz parent to absorb it (contrast R16B's spreadz x ntrades "
        "triple, which died to an existing spreadz parent). The spreadz/"
        "lens composite-weighting law is the strongest OOS-enhancement "
        "pattern of R16: seven ret>1.4 members, OOS stronger than IS, "
        "crowned by premiumlevel_dur x spreadz x ltshare at ret 1.79 -- "
        "exactly the two multipliers ported here. Economically: "
        "sustained aggressor-validated touch extremity that coincides "
        "with BOTH an unusual quoting-cost regime and stretched block "
        "participation is the footprint being built when holding the "
        "opposite side is most expensive -- continuation sharpened by "
        "two independent liquidity-side conditions. Gate: train 55d / "
        "OOS 10d + 1d embargo, purged day-blocked walk-forward; per "
        "horizon IS+OOS NW |t| >= 2.0, retention >= 0.5 same sign, |mean "
        "IC| >= 0.03 IS and OOS; panel |Spearman| <= 0.85; pooled dedup "
        "|Spearman| <= 0.85. Predicted POSITIVE RankIC at 15-900s; "
        "double-product sparsity under the IC floor and dedup vs the "
        "unweighted parent are the death channels. Warm-up null, never "
        "zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, quoted_spread_ticks, large_trade_share_60s",
    inspiration=(
        "iter-003 R17A brief direction 7: lens x spreadz double-"
        "conditioning (ret>1 OOS-enhancement law) ported to the "
        "touchconc ofi-agree carrier, which has no spreadz member."
    ),
    compute=compute,
)
