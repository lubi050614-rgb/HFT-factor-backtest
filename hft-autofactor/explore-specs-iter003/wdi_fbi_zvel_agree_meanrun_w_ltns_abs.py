"""Explore-lane prototype spec (iter-003 R17, family R17A).

wdi_fbi_zvel_agree_meanrun_w_ltns_abs: the all-5-horizon wdi x fbi meanrun
carrier weighted by |z_300(large_trade_net_share_60s)| -- the R16 champion
lens on a carrier whose only tested weights are book-internal (wdi,
agree_max) and spread-z.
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
    """sign(wdi vel) x |z_300(ltns)| x mean depth-vs-reserve episode len."""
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
    return part.select((mean_run * vw.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_ltns_abs",
    mechanism=(
        "Block-flow footprint weight on the wdi x fbi meanrun carrier: the "
        "mean length of trailing-300s episodes where the 5-level depth-"
        "weighted z-velocity and the full-book z-velocity point the same "
        "way, signed by the wdi velocity, weighted by |z_300("
        "large_trade_net_share_60s)|. On this carrier R16C tested ONLY "
        "book-internal belief weights: agree_max patricided the w_wdi "
        "parent (+0.1565@15s, t +31.58, all five horizons, rho 0.9160), "
        "and the R16 lens mine has never touched it. The lens-vs-belief "
        "strength order is carrier-dependent (R16: trade lens beat "
        "agree_max on five_one xwin persist, agree_max won on wdi_fbi and "
        "five_one_odd) -- so whether the trade-behavior MAGNITUDE adds on "
        "a dissent-free coherence carrier is an open question the R17A "
        "brief explicitly assigns. A long depth-vs-reserve coherence run "
        "while block-size flow leans hard is visible depth and hidden "
        "reserve moving together WITH institutional prints active -- "
        "three-layer commitment. Gate: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward; per horizon IS+OOS NW |t| >= "
        "2.0, retention >= 0.5 same sign, |mean IC| >= 0.03 IS and OOS; "
        "panel |Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. "
        "Predicted POSITIVE RankIC at 15-900s; dedup vs the agree_max and "
        "w_wdi parents is the primary death channel. Warm-up null, never "
        "zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17A brief direction 4: wdi_fbi_zvel_agree_meanrun got "
        "only the agree_max lens in R16C; port the R16 champion trade-"
        "behavior lens (ltns magnitude)."
    ),
    compute=compute,
)
