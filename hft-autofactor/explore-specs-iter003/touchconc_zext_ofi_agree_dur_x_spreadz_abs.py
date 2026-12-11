"""Explore-lane prototype spec (iter-003 R18, family R18D).

touchconc_zext_ofi_agree_dur_x_spreadz_abs: the LENS-FREE ret-enhancement
cross on the ofi-agree touch-concentration extremity duration carrier -- the
spread-z axis alone, isolating whether the R17-admitted lens x spreadz
doubles need their lens at all.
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
    """sign(touch z) x ofi-confirmed extreme share x |spread z|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((share * zc.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_x_spreadz_abs",
    mechanism=(
        "The lens-FREE ret-enhancement cell on the ofi-agree carrier: "
        "the admitted touchconc_zext_ofi_agree_dur (trailing-300s share "
        "of rows with |z_300(touch-concentration asymmetry)| >= 1.5 "
        "AND z_300(ofi_15s) sharing the extremity's sign, signed by the "
        "extremity direction) multiplied by |z_300(quoted_spread_ticks)"
        "| ALONE. R17A admitted the two LENS x spreadz doubles of this "
        "carrier (ltshare x spreadz at +0.1568 ret 1.32, which "
        "negative-rho-replaced the fade spreadz leg at rho -0.9681) -- "
        "but the single spreadz cross was never built, so the marginal "
        "content of the lens inside those doubles is unmeasured. This "
        "is the ablation cell: sustained aggressor-validated touch "
        "extremity under an unusual quoting-cost regime, with no "
        "participation condition -- continuation being built exactly "
        "when holding the opposite side is expensive. If it dominates "
        "the doubles, the lens was dead weight; if it collapses to the "
        "unweighted parent, the ret axis needs the lens to bite. "
        "Split: train 55d / OOS 10d + 1d embargo, purged day-blocked "
        "walk-forward. Criteria: RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean IC|"
        ">=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at "
        "15-900s; dedup vs the unweighted parent and the admitted "
        "ltshare x spreadz double is the primary death channel. "
        "Warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R18D brief direction 4: the ret axis on the ofi-agree "
        "carrier -- the brief's ltshare-weighted spreadz cross is "
        "already the R17-admitted x_spreadz_abs_w_ltshare_abs (product-"
        "identical), so the genuinely new ret cell is the lens-free "
        "spreadz ablation."
    ),
    compute=compute,
)
