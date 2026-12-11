"""Explore-lane prototype spec (iter-003 R18, family R18D).

wdi_fbi_zvel_agree_meanrun_ltns_gate_x_spreadz_abs: the R17-admitted
block-flow-gated depth-vs-reserve coherence carrier crossed with the ret-
enhancement axis -- gate + |z_300(quoted_spread_ticks)| double condition.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5      # 5 x 3s rows = 15s velocity lookback
LGATE = 1.0  # |z_300(large_trade_net_share_60s)| regime threshold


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
    """sign(wdi vel) x mean episode len x 1[ltns regime] x |spread z|."""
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
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    blocks_now = (zl.abs() >= LGATE).cast(pl.Float64)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (mean_run * vw.sign() * blocks_now * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_ltns_gate_x_spreadz_abs",
    mechanism=(
        "Gate + ret-axis double condition on the depth-vs-reserve "
        "coherence carrier: the admitted wdi_fbi_zvel_agree_meanrun_"
        "ltns_gate (mean length of trailing-300s episodes where the "
        "5-level depth-weighted z-velocity and the full-book z-"
        "velocity point the same way, signed by the wdi velocity, "
        "emitted ONLY while |z_300(large_trade_net_share_60s)| >= 1.0 "
        "-- R17 admission at t +25.89) further multiplied by |z_300("
        "quoted_spread_ticks)|. Spread-z is the ONE weighting axis "
        "with consistent OOS enhancement (ret 1.16-1.84 on composite "
        "families; the carrier's volregime x spreadz cousin posted "
        "+0.1232 ret 1.58 in R17), and the gate is the PURE regime "
        "form R17 lesson 6 identified as cleaner than weighting. The "
        "triple condition isolates long coherence runs between visible "
        "depth and hidden reserve that persist while institutional "
        "prints are stretched AND quoting itself is stressed: the two "
        "book halves moving together exactly when big orders are "
        "active AND market-making is under pressure -- coherence with "
        "skin in the game paid for in the costliest backdrop. Split: "
        "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward. Criteria: RankIC-primary: per horizon IS+OOS Newey-"
        "West |t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 "
        "and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled "
        "dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at 15-"
        "900s; gate-x-weight sparsity under the floor and dedup vs the "
        "gated parent and the volregime x spreadz sibling are the "
        "death channels. Warm-up null, exact zero outside block-regime "
        "rows."
    ),
    info_set=(
        "wdi, total_bid_vol, total_ask_vol, large_trade_net_share_60s, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R18D brief direction 7: the admitted ltns-gated "
        "wdi_fbi meanrun carrier crossed with the spread-z ret axis "
        "(gate + ret-axis composition)."
    ),
    compute=compute,
)
