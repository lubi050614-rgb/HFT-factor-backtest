"""Explore-lane prototype spec (iter-003 round 17, family R17B).

ofi_zext_fade_minus_persist_dur_150s_w_ltns_abs: the admitted R16C ofi-base
regime DIFFERENCE (fade share - persist share over 150s, state-signed)
weighted by |z_300(large_trade_net_share_60s)| -- the R16 champion
trade-behavior lens applied to the ofi difference carrier.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade150 - persist150) x (-sign(z_ofi)) x |z_300(ltns)|."""
    zo = _z(pl.col("ofi_15s"), W)
    mag = zo.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zo.sign()) * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_minus_persist_dur_150s_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint conviction on the ofi regime DIFFERENCE: "
        "the admitted R16C ofi fade-minus-persist 150s carrier (fade "
        "share MINUS persist share of |z_300(ofi_15s)|, state-signed) "
        "weighted by |z_300(large_trade_net_share_60s)|. Executed-flow "
        "exhaustion under an UNUSUAL signed block-trade footprint is the "
        "institutional read of the balance: an aggressor pile that spent "
        "two and a half minutes unwinding WHILE large prints lean one "
        "way marks the big money actively exiting its own momentum, "
        "versus the same balance under a quiet footprint which is retail "
        "churn. The lens is magnitude-weighted (absolute z) so both "
        "block-flow directions amplify, keeping the carrier's own state "
        "signing. The parent was admitted with a low panel corr (0.220 "
        "vs ofi_60s), so the dedup wall is the parent ITSELF: the lens "
        "must add the increment rather than rescale it. R16 ordering "
        "law: trade-behavior lens > belief > consensus mean on dur "
        "carriers. Gate: purged day-blocked walk-forward, 55d train / "
        "10d OOS + 1d embargo; per horizon IS+OOS Newey-West |t| >= 2.0, "
        "retention >= 0.5 same sign, |IS mean IC| >= 0.03 and |OOS mean "
        "IC| >= 0.03; panel |Spearman| <= 0.85; pooled dedup |Spearman| "
        "<= 0.85. Warm-up null."
    ),
    info_set="ofi_15s, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17B brief direction 3: difference x weighting -- the "
        "admitted ofi 150s difference carrier weighted by the R16 "
        "champion trade-behavior lens |z_300(large_trade_net_share_60s)|."
    ),
    compute=compute,
)
