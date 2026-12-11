"""Explore-lane prototype spec (iter-003 round 17, family R17B).

touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs: the R16C champion
regime DIFFERENCE (fade share - persist share over 150s on the touch-conc
base, state-signed) weighted by |z_300(large_trade_net_share_60s)| -- the
R16 champion trade-behavior lens applied to the difference carrier.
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
    """(fade150 - persist150) x (-sign(z)) x |z_300(ltns)|."""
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
    name="touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint conviction on the proven regime DIFFERENCE: "
        "the R16C champion touchconc fade-minus-persist 150s carrier "
        "(fade share MINUS persist share of |z_300(touch-conc)|, state-"
        "signed) weighted by |z_300(large_trade_net_share_60s)| -- the "
        "R16 lens KING (large-trade net share crowned the trade-behavior "
        "lens vein, champion t 34.55 on the five_one carrier), never yet "
        "applied to the difference template. When the top-of-book "
        "commit-vs-unwind balance tips under an UNUSUAL signed block-"
        "trade footprint, the regime flip is institutional rather than "
        "noise: large one-sided prints coinciding with a fading extreme "
        "mark the big money leaving the level it just held, while the "
        "same balance under a quiet footprint is retail churn. The "
        "lens is magnitude-weighted (absolute z) so BOTH block-flow "
        "directions amplify, keeping the carrier's own state signing. "
        "R16 ordering law on dur carriers: trade-behavior lens > belief "
        "> consensus mean. Gate: purged day-blocked walk-forward, 55d "
        "train / 10d OOS + 1d embargo; per horizon IS+OOS Newey-West "
        "|t| >= 2.0, retention >= 0.5 same sign, |IS mean IC| >= 0.03 "
        "and |OOS mean IC| >= 0.03; panel |Spearman| <= 0.85; pooled "
        "dedup |Spearman| <= 0.85 -- rho against the admitted 150s "
        "difference parent is the primary death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17B brief direction 3: difference x weighting -- the "
        "R16C champion difference carrier weighted by the R16 champion "
        "trade-behavior lens |z_300(large_trade_net_share_60s)|."
    ),
    compute=compute,
)
