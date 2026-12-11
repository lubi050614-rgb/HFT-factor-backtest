"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_fbi_zvel_agree_meanrun_w_ltshare_abs: TRADE-PARTICIPATION lens weighting
of the all-5-horizon wdi x fbi meanrun carrier -- the third-axis weight of
the watchlist pair 4 differentiation (the ltns instantiation was already
built in R17A); mean length of trailing-300s wdi-vs-full-book z-velocity
agreement episodes, signed by the wdi velocity and weighted by
|z_300(large_trade_share_60s)|.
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
    """sign(wdi vel) x |z_300(participation)| x mean agreement episode len."""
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
    zp = _z(pl.col("large_trade_share_60s"), W)
    return part.select((mean_run * vw.sign() * zp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_ltshare_abs",
    mechanism=(
        "Trade-participation lens on the wdi x fbi meanrun carrier -- "
        "the third-axis weight of the watchlist pair 4 differentiation: "
        "the admitted all-5-horizon carrier (mean length of trailing-"
        "300s episodes where the 5-level depth-weighted z-velocity and "
        "the full-book z-velocity point the same way, signed by the wdi "
        "velocity) weighted by |z_300(large_trade_share_60s)|. The "
        "brief's third-axis slot names the ltns instantiation, which "
        "R17A already built, so the participation axis -- the UNSIGNED "
        "regime twin of ltns, never touched on this carrier -- takes "
        "the slot. The two axes read different economics: ltns asks "
        "which WAY the big prints lean, ltshare asks how much of the "
        "tape IS institutional; a long depth-vs-reserve coherence run "
        "building while large-print participation is itself stretched is "
        "visible depth and hidden reserve re-posting in step with "
        "program-level activity -- the carrier's continuation "
        "information concentrated into the regime where resting "
        "commitment is being backed by the largest participants -- "
        "while participation-neutral windows are suppressed. The "
        "participation axis is proven alive as a differentiator: it "
        "won the R17 watchlist strike on the wdi fade dur carrier (rho "
        "0.9468 patricide). Split: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. Criteria: RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<="
        "0.85; pooled dedup |Spearman|<=0.85. Predicted POSITIVE "
        "RankIC at 15-900s; dedup vs the admitted agree_max / volregime "
        "/ ltns weightings of this carrier is the primary death "
        "channel. Warm-up null, never zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, large_trade_share_60s",
    inspiration=(
        "iter-003 R18B brief watchlist pair 4: third-axis weighting of "
        "the wdi_fbi meanrun carrier -- the brief's ltns instantiation "
        "was built in R17A, so the untested participation (ltshare) "
        "axis takes the third-weight slot."
    ),
    compute=compute,
)
