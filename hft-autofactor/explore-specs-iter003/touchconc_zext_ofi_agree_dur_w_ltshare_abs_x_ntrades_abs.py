"""Explore-lane prototype spec (iter-003 R18, family R18D).

touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_ntrades_abs: tempo-lens second
weighting on the R17A star carrier -- block PARTICIPATION share x print TEMPO,
the two independent trade-behavior regime coordinates composed on
flow-validated touch extremity duration.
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
    """sign x extreme share x |ltshare z| x |ntrades z|."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zf.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zn = _z(pl.col("n_trades_60s"), W)
    return part.select(
        (share * zc.sign() * zl.abs() * zn.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_ntrades_abs",
    mechanism=(
        "Tempo-lens second weighting on the R17A star carrier: the "
        "admitted touchconc_zext_ofi_agree_dur_w_ltshare_abs (+0.1784 "
        "at 15s, the round's highest IC, rho 0.9191 patricide) further "
        "multiplied by |z_300(n_trades_60s)|. ltshare and ntrades are "
        "the two INDEPENDENT unsigned trade-behavior regime "
        "coordinates R16 established (participation share answers how "
        "much of the tape is block-size; print tempo answers how "
        "densely prints arrive -- R16's law: same family, no mutual "
        "swallowing, each carries increment). The volregime cross on "
        "this star was claimed by the R18A sibling family, so this "
        "spec deepens the star along the trade-behavior axis instead: "
        "aggressor-validated touch extremity persisting while large-"
        "print participation is stretched AND the tape is in a print "
        "flurry (or an unusual silence) is the displayed footprint "
        "being fed in the most active execution regime -- commitment "
        "confirmed from both the size and the arrival-rate coordinates "
        "of the tape. Direction-free magnitudes keep the carrier's "
        "extremity-sign convention intact. Split: train 55d / OOS 10d "
        "+ 1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|"
        "<=0.85. Predicted POSITIVE RankIC at 15-900s; double-product "
        "sparsity under the floor and dedup vs the star parent and the "
        "spreadz/ltshare double are the death channels. Warm-up null, "
        "never zero-filled."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s, "
        "large_trade_share_60s, n_trades_60s"
    ),
    inspiration=(
        "iter-003 R18D brief directions 4-5 (adapted): second-axis "
        "deepening of the star carrier; the volregime cross was taken "
        "by the concurrent R18A family, so the tempo lens supplies the "
        "independent trade-behavior axis."
    ),
    compute=compute,
)
