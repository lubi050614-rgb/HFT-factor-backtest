"""Explore-lane prototype spec (iter-003 round 18, family R18B).

touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs_x_spreadz_abs: the
spread-z RETRY on the ADMITTED STRONGER base -- the R17B ltns-weighted
touchconc regime DIFFERENCE champion (true-replaced the R16C champion at rho
0.9035) crossed with |z_300(quoted_spread_ticks)|; the R17 spreadz
interaction on the unweighted 150s carrier was contested, so the double
condition is rebuilt on the lensed base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 150s peak marking the fade state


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
    """(fade150 - persist150) x (-sign(z)) x |z_300(ltns)| x |z_300(spread)|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    zs = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * zl.abs() * zs.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs_x_spreadz_abs",
    mechanism=(
        "Spread-z double condition rebuilt on the ADMITTED STRONGER base: "
        "the touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs "
        "carrier (R17B lens-weighted regime DIFFERENCE -- fade share "
        "MINUS persist share of |z_300(touch-concentration)| over 150s, "
        "state-signed, weighted by |z_300(large_trade_net_share_60s)|; "
        "true-replaced the R16C unweighted champion at rho 0.9035) "
        "multiplied by |z_300(quoted_spread_ticks)|. Watchlist pair 3, "
        "150s member: the R17 spreadz interaction on the UNWEIGHTED "
        "150s carrier was contested, and the R18B brief directs the "
        "retry on the stronger lensed base. The ret>1 spreadz law (seven "
        "ret>1 composites in R16; wdi_fbi double-condition ret 1.58 in "
        "R17) says unusual spread states enhance OOS: a commit-vs-unwind "
        "tipping point with block-flow conviction resolving while the "
        "quote is WIDE is a deliberated, costly regime flip (quoters "
        "paying the adverse-selection premium to step away), while the "
        "same tipped balance in a TIGHT state is urgency without cover; "
        "spread-neutral windows are suppressed by the weight. The "
        "triple-condition stack (difference x block lens x spread "
        "regime) concentrates the reversal read into the costliest "
        "episodes. Split: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. Criteria: RankIC-primary: per horizon "
        "IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted NEGATIVE RankIC at "
        "15-300s; dedup vs the ltns parent and the contested unweighted "
        "spreadz sibling is the primary death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_net_share_60s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R18B brief watchlist pair 3: spreadz retry on the "
        "150s difference member -- rebuilt on the admitted stronger "
        "ltns-weighted base (R17B true replacement at rho 0.9035) "
        "instead of the contested unweighted carrier."
    ),
    compute=compute,
)
