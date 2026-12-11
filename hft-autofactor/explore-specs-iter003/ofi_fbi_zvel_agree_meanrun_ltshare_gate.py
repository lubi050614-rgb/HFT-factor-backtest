"""Explore-lane prototype spec (iter-003 R18, family R18C).

ofi_fbi_zvel_agree_meanrun_ltshare_gate: the ofi spell-lineage meanrun
carrier (mean length of executed-flow/deep velocity-agreement episodes,
signed by the ofi velocity) gated by the CURRENT large-trade participation
regime -- emitted only while |z_300(large_trade_share_60s)| >= 1.0.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5      # 5 x 3s rows = 15s velocity lookback
LGATE = 1.0  # two-sided |z_300(large_trade_share_60s)| regime threshold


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
    """sign(ofi vel) x mean episode len x 1[|ltshare z| >= 1.0 now]."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zl = _z(pl.col("large_trade_share_60s"), W)
    bigpart_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select((mean_run * vf.sign() * bigpart_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_agree_meanrun_ltshare_gate",
    mechanism=(
        "Executed-flow-vs-reserve coherence runs gated on institutional "
        "PRESENCE: the ofi_fbi_zvel_agree_meanrun lineage carrier (mean "
        "length of trailing-300s episodes where the aggressor-flow "
        "ofi_15s z-velocity and the full-book z-velocity point the same "
        "way, signed by the flow velocity) emitted ONLY while |z_300("
        "large_trade_share_60s)| >= 1.0 right now -- the fraction of "
        "volume consumed by large prints stretched OR compressed at "
        "least 1sigma vs its own trailing norm; rows outside the "
        "participation regime are exactly zero. Lens-as-GATE completing "
        "the R17 book-pair port: wdi_fbi got ltns/tradegap gates, "
        "oir_fbi gets the ltshare gate this round, and the ofi base -- "
        "the EXECUTED taker layer coupled to the deep reserve, the most "
        "orthogonal spell branch (lowest-rho spell swap 0.8501) -- gets "
        "it here. Long taker-vs-reserve agreement runs while large-print "
        "participation departs from routine are aggressive trades and "
        "resting-inventory motion staying jointly one-directional inside "
        "the big-order arena; the same coherence on routine participation "
        "is displacement nobody large has paid for. The two-sided "
        "magnitude keeps the gate direction-free (direction belongs to "
        "the carrier sign). Gate: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. RankIC-primary: per horizon "
        "IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at "
        "15-300s; gate sparsity under the floor and dedup vs the "
        "w_ofi_abs weighted sibling and the oir_fbi ltshare-gate sibling "
        "are the death channels. Warm-up null, exact zero outside "
        "participation-regime rows."
    ),
    info_set="ofi_15s, total_bid_vol, total_ask_vol, large_trade_share_60s",
    inspiration=(
        "iter-003 R18C brief direction 10-11: lens-gate form expansion -- "
        "ltshare regime gate on the ofi_fbi meanrun carrier, extending "
        "the R17 wdi_fbi gate port across the book-pair bases."
    ),
    compute=compute,
)
