"""Explore-lane prototype spec (iter-003 R18, family R18C).

touchconc_zext_ofi_agree_dur_ntrades_gate: the admitted ofi-agree touch-
concentration extremity duration carrier gated by the CURRENT trade-count
tempo regime -- emitted only while |z_300(n_trades_60s)| >= 1.0. Completes
the lens set on this carrier (ltns/ltshare gates admitted R17).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold
TGATE = 1.0  # two-sided |z_300(n_trades_60s)| tempo regime threshold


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
    """sign(touch z) x confirmed-extreme share x 1[|tempo z| >= 1.0 now]."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zn = _z(pl.col("n_trades_60s"), W)
    tempo_now = (zn.abs() >= TGATE).cast(pl.Float64)
    return part.select((share * zc.sign() * tempo_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_ntrades_gate",
    mechanism=(
        "Flow-validated extremity read through the print-tempo regime: "
        "the admitted touchconc_zext_ofi_agree_dur (R13 -- trailing-300s "
        "share of rows with |z_300(touch-concentration asymmetry)| >= "
        "1.5 AND z_300(ofi_15s) sharing the extremity's sign, signed by "
        "the extremity direction) emitted ONLY while |z_300(n_trades_60s)| "
        ">= 1.0 right now -- the print count stretched OR compressed at "
        "least 1sigma vs its own trailing norm; rows inside routine tempo "
        "are exactly zero. Lens-as-GATE completing the lens set on this "
        "carrier: R17 admitted the ltns and ltshare gates (t 18.2/18.1); "
        "the tempo lens is the third distinct trade-behavior axis (R16 "
        "law: the lenses carry different information, and the tempo gate "
        "was proved alive on odd_wdi at t 21.91). Aggressor-validated "
        "touch extremity building during a print flurry is the footprint "
        "being constructed AND consumed in real time -- the validation "
        "is paid for; the two-sided gate also admits tempo-void rows "
        "where validated extremity accumulates unexecuted. Direction "
        "belongs to the carrier sign; the two-sided magnitude keeps the "
        "gate direction-free. Gate: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. RankIC-primary: per horizon "
        "IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at "
        "15-900s; gate sparsity under the floor and dedup vs the "
        "ltns/ltshare-gate siblings and the w_ltshare_abs weighting "
        "member are the death channels. Warm-up null, exact zero outside "
        "tempo-regime rows."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, n_trades_60s",
    inspiration=(
        "iter-003 R18C brief direction 13: lens-gate form expansion -- "
        "ntrades tempo gate completes the lens set on the touchconc "
        "ofi-agree carrier (ltns/ltshare gates admitted R17)."
    ),
    compute=compute,
)
