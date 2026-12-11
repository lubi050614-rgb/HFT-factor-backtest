"""Explore-lane prototype spec (iter-003 round 18, family R18A).

wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltshare_abs: compose the
volregime cross with the UNSIGNED participation magnitude on the wdi x fbi
meanrun carrier -- the _x_volregime_abs_x_spreadz_abs double is admitted, so
this pairs the volregime cross with the ltshare weight instead.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(wdi vel) x mean run x |rv z| x |ltshare z|."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zv = _z(pl.col("rv_300s"), W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        (mean_run * vw.sign() * zv.abs() * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltshare_abs",
    mechanism=(
        "Volregime cross composed with the participation magnitude on "
        "the wdi x fbi meanrun carrier: the admitted wdi_fbi_zvel_"
        "agree_meanrun (mean length of trailing-300s episodes where "
        "the 5-level depth-weighted z-velocity and the full-book z-"
        "velocity point the same way, signed by the wdi velocity) "
        "weighted by |z_300(rv_300s)| AND |z_300(large_trade_share_"
        "60s)| jointly. The carrier's admitted doubles so far are "
        "volregime x spread-z (ret 1.58) and the single book-internal "
        "weights; the ltshare coordinate is untested here and answers "
        "a direction-free question the signed-net-flow coordinate "
        "cannot -- how much of the tape is block-size while the "
        "coherence holds. Per the R16 lens law ltshare and ltns are "
        "same-family but do not eat each other, and ltshare twice "
        "beat trade_imbalance in R16 head-to-heads. A depth-vs-"
        "reserve coherence run holding through a non-routine vol "
        "state while large-print participation dominates volume is "
        "institutional-arena coherence -- the structure big orders "
        "are present inside, not retail churn around it. Gate "
        "(runner-baked): split = \"train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward\"; criteria = \"RankIC-"
        "primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted POSITIVE RankIC at 15-900s; "
        "triple-product sparsity under the IC floor and dedup rho "
        "against the volregime parent and the ltns-weight sibling are "
        "the death channels. Warm-up null, never zero-filled."
    ),
    info_set=(
        "wdi, total_bid_vol, total_ask_vol, rv_300s, "
        "large_trade_share_60s"
    ),
    inspiration=(
        "iter-003 R18A brief direction 8: volregime cross + ltshare "
        "weight on the wdi_fbi meanrun carrier -- the spread-z double "
        "is already admitted, so pair volregime with the unsigned "
        "participation magnitude."
    ),
    compute=compute,
)
