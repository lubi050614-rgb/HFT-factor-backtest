"""Explore-lane prototype spec (iter-003 round 18, family R18B).

touchconc_zext_fade_minus_persist_dur_60s_w_ltns_abs: BLOCK-FLOW lens
weighting of the ret-1.67 champion WINDOW of the touchconc regime
DIFFERENCE -- trailing-60s fade share MINUS persist share of
|z_300(touch-conc)|, state-signed, weighted by
|z_300(large_trade_net_share_60s)|; the 60s member is unweighted so far.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (champion ret window)
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 60s peak marking the fade state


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
    """(fade60 - persist60) x (-sign(z)) x |z_300(ltns)|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_60s_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint conviction on the CHAMPION RETENTION window "
        "of the regime difference: the admitted touchconc "
        "fade-minus-persist 60s carrier (trailing-60s fade share MINUS "
        "persist share of |z_300(touch-concentration)|, state-signed; "
        "the ret-1.67 champion window of the R17B difference family) "
        "weighted by |z_300(large_trade_net_share_60s)| -- lineage "
        "deepening: the 60s member is unweighted so far while the 150s "
        "member's ltns version already true-replaced the R16C champion "
        "at rho 0.9035. The one-minute balance reads the commit-vs-"
        "unwind tipping at its FASTEST clock, and a minute whose top-of-"
        "book tilt just flipped while an unusual signed block-trade "
        "footprint leans one way is institutional exhaustion/entry being "
        "EXECUTED at the tip rather than retail churn smoothed into the "
        "150s champion: the lens concentrates the fastest reversal read "
        "into the episodes where the big money is visibly present. "
        "Magnitude-weighted so both block directions amplify while the "
        "carrier keeps its state signing. Split: train 55d / OOS 10d + "
        "1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Predicted NEGATIVE RankIC at 15-300s under the fade-"
        "dominance-reversal convention; dedup vs the unweighted 60s "
        "parent and the 150s ltns sibling is the primary death "
        "channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18B brief lineage direction 5: lens weighting of the "
        "unweighted 60s member of the touchconc fade-minus-persist "
        "difference -- the ret-1.67 champion window."
    ),
    compute=compute,
)
