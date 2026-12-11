"""Explore-lane prototype spec (iter-003 round 18, family R18B).

touchconc_zext_fade_minus_persist_dur_300s_w_ltshare_abs: TRADE-PARTICIPATION
lens weighting of the IC-highest (300s) member of the touchconc regime
DIFFERENCE -- trailing-300s fade share MINUS persist share of
|z_300(touch-conc)|, state-signed, weighted by
|z_300(large_trade_share_60s)|; second lens on the long balance clock.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window AND share window (long balance)
W2 = 100    # 100 x 3s rows = 300s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 300s peak marking the fade state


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
    """(fade300 - persist300) x (-sign(z)) x |z_300(participation)|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zp = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * zp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_300s_w_ltshare_abs",
    mechanism=(
        "Participation-weighted five-minute regime ledger: the admitted "
        "touchconc_zext_fade_minus_persist_dur_300s carrier (trailing-"
        "300s fade share MINUS persist share of |z_300("
        "touch-concentration)|, state-signed -- the IC-highest member "
        "of the difference family at the long balance clock) weighted "
        "by |z_300(large_trade_share_60s)|, the SECOND lens on the 300s "
        "member (its ltns twin is batch-mate number one). The "
        "participation axis asks a different question than the "
        "directional ltns axis: not which way the big prints lean, but "
        "how much of the tape IS institutional; a five-minute commit-"
        "vs-exhaustion ledger whose net balance tips while large-print "
        "participation is itself stretched is the reserve wall being "
        "rebuilt or abandoned IN STEP with program-level activity -- "
        "the slow regime flip backed by the largest participants -- "
        "while the same ledger on a participation-neutral tape may be "
        "queue rotation. Participation weighting is the proven "
        "watchlist differentiator (R17 rho 0.9468 patricide on the wdi "
        "fade dur carrier). Split: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. Criteria: RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<="
        "0.85; pooled dedup |Spearman|<=0.85. Predicted NEGATIVE "
        "RankIC at 15-900s; dedup vs the unweighted 300s parent, the "
        "ltns batch sibling and the 150s window sibling is the primary "
        "death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_share_60s",
    inspiration=(
        "iter-003 R18B brief lineage direction 6: second lens on the "
        "300s IC-highest member of the touchconc fade-minus-persist "
        "difference -- the participation axis after the ltns axis."
    ),
    compute=compute,
)
