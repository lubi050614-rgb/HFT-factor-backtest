"""Explore-lane prototype spec (iter-003 round 18, family R18A).

odd_wdi_quad_dur_volregime_gate: the deep odd-man dissent carrier gated by
the CURRENT volatility regime -- emitted only while |z_300(rv_300s)| >= 1.0,
zero elsewhere. The volregime WEIGHTING of this carrier died in R17C (killed
by the agree_max/ltshare family); the GATE form is the purer interaction
form R17 proved alive, and it has never touched the volregime axis.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5      # 5 x 3s rows = 15s velocity lookback
VGATE = 1.0  # |z_300(rv_300s)| regime threshold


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
    """sign(odd wdi) x odd share x 1[|rv z| >= 1.0 now]."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zv = _z(pl.col("rv_300s"), W)
    volregime_now = (zv.abs() >= VGATE).fill_null(False).cast(pl.Float64)
    return part.select((share * sw * volregime_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_volregime_gate",
    mechanism=(
        "Volregime as GATE on the deep odd-man carrier: the admitted "
        "odd_wdi_quad_dur (trailing-300s share of rows where resting "
        "oir, live ofi_15s and executable touch-conc z-velocity all "
        "AGREE while the 5-level depth-imbalance wdi ALONE points the "
        "other way, signed by the odd depth layer) emitted ONLY while "
        "|z_300(rv_300s)| >= 1.0 right now; rows outside the non-"
        "routine-volatility regime are exactly zero. The volregime "
        "WEIGHTING of this carrier died in R17C (killed by the agree_"
        "max/ltshare family), but R17's form law says lens-as-gate "
        "(multiplicative zeroing) is a PURER interaction form than "
        "weighting -- the gate keeps the carrier's full magnitude "
        "structure and merely restricts it to the rows where the "
        "volatility state is non-routine, rather than re-scaling "
        "every row by a magnitude that is often near-neutral. The "
        "split: lone depth dissent holding while volatility is "
        "stretched far from norm is iceberg-scale absorption under "
        "turbulence (the costliest dissent to maintain), and one "
        "holding through compressed vol is quiet informed placement "
        "-- either non-routine vol state concentrates the lone-"
        "dissent continuation, while vol-neutral windows carry exact "
        "zero. The two-sided magnitude keeps the gate direction-free. "
        "Gate (runner-baked): split = \"train 55d / OOS 10d + 1d "
        "embargo, purged day-blocked walk-forward\"; criteria = "
        "\"RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted POSITIVE RankIC signed by the "
        "odd wdi at 15-900s; gate sparsity under the IC floor and "
        "dedup vs the agree_max/spread-z weighted siblings and the "
        "dead volregime-weight parent are the death channels. Warm-up "
        "null, exact zero outside vol-regime rows."
    ),
    info_set="oir, ofi_15s, wdi, rv_300s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18A brief direction 14: volregime GATE form on the "
        "odd_wdi quartet carrier -- the purer interaction form R17 "
        "proved alive, replacing the dead single weight."
    ),
    compute=compute,
)
