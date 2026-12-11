"""Explore-lane prototype spec (iter-003 R18, family R18D).

odd_wdi_quad_dur_w_agree_max_abs_x_volregime_abs: the king axis crossed onto
the belief-weighted deep odd-man dissent carrier -- the natural sibling of the
R16-admitted spreadz cross (t 21.88, ret 1.55).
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
    """sign(odd wdi) x max |z| of agreeing trio x odd share x |rv z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs())
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * sw * agree_ext * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_agree_max_abs_x_volregime_abs",
    mechanism=(
        "King axis on the belief-weighted dissent carrier: the live "
        "odd_wdi_quad_dur_w_agree_max_abs (trailing-300s share of rows "
        "where resting oir, live ofi_15s and touch-conc z-velocity all "
        "agree while deep wdi ALONE dissents, signed by the odd depth "
        "layer, weighted by the MAX |z_300| of the agreeing visible "
        "trio) multiplied by |z_300(rv_300s)|. The R16-admitted "
        "SPREADZ cross of this exact carrier (t 21.88, ret 1.55) "
        "proved the ret-axis sibling line alive; the volregime cross "
        "is the natural sibling the brief selects -- and the R17 "
        "lesson is explicit: the UNweighted volregime cross on this "
        "base passed screen but died pooled dedup (rho 0.92 vs the "
        "ltshare/odd_wdi siblings), so belief-weighting is the "
        "required differentiator. Committed lone depth dissent against "
        "a conviction-concentrated visible trio, persisting while the "
        "volatility regime itself is stretched, is iceberg-scale "
        "informed placement held through turbulence -- the odd-cell "
        "regularity (committed dissent continues in its OWN direction) "
        "under the costliest risk backdrop. Split: train 55d / OOS "
        "10d + 1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|"
        "<=0.85. Predicted POSITIVE RankIC signed by the odd wdi at "
        "15-900s; dedup vs the spreadz-cross sibling and the dead "
        "unweighted volregime cousin is the primary death channel. "
        "Warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, rv_300s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18D brief direction 13: agree_max-weighted dissent "
        "carrier crossed with the king axis -- the volregime sibling "
        "of the R16-admitted spreadz cross (t 21.88, ret 1.55)."
    ),
    compute=compute,
)
