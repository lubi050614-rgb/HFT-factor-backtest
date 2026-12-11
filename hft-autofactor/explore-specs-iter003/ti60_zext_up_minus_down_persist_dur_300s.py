"""Explore-lane prototype spec (iter-003 round 17, family R17B).

ti60_zext_up_minus_down_persist_dur_300s: a NEW opposing-structure pair --
trailing-300s share of rows where z_300(trade_imbalance_60s) sits at a BUY-
side extreme (>= +1.5sigma) MINUS the share of rows at a SELL-side extreme
(<= -1.5sigma). Directional extremity-persistence balance: which SIDE's
dominance has been HELD, not merely visited.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z AND share window
GATE = 1.5  # |z_300| extremity threshold per side


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """trailing share(z >= +G) - trailing share(z <= -G); sign = side."""
    zt = _z(pl.col("trade_imbalance_60s"), W)
    up = (zt >= GATE).fill_null(False).cast(pl.Float64)
    down = (zt <= -GATE).fill_null(False).cast(pl.Float64)
    up_share = up.rolling_mean(window_size=W, min_samples=W)
    down_share = down.rolling_mean(window_size=W, min_samples=W)
    return part.select((up_share - down_share).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ti60_zext_up_minus_down_persist_dur_300s",
    mechanism=(
        "Directional commitment balance of the aggressor-imbalance "
        "regime: the trailing-300s share of rows where z_300(trade_"
        "imbalance_60s) >= +1.5sigma (BUY-side extremity held) MINUS the "
        "share where it <= -1.5sigma (SELL-side extremity held). The "
        "brief's buy-dominance-persistence vs sell-dominance-persistence "
        "opposing pair, built from the signed flow column's OWN extremity "
        "visits rather than from any precomputed directional column. The "
        "two states are the faces of one regime -- which SIDE's extreme "
        "imbalance the tape spent its time HOLDING -- and they are not "
        "complements (a window can hold neither, i.e. sub-extreme flow), "
        "so the difference leaves a genuine residual balance. A five-"
        "minute span that HELD buy-side extremity persistently is a "
        "sustained accumulation programme (continuation up), the mirror "
        "is distribution; the balance reads the NET held commitment, not "
        "the instantaneous imbalance level (which is the panel column "
        "itself) and not the same-sign persistence rate (ofi_sign_"
        "persist_60s family). Extremity-gated duration keeps rank "
        "correlation with panel trade_imbalance_60s bounded. Predicted "
        "POSITIVE RankIC at 15-900s (held side continues); the gate "
        "accepts either sign. Dedup walls: panel trade_imbalance_60s and "
        "the persist/fade dur family. Gate: purged day-blocked walk-"
        "forward, 55d train / 10d OOS + 1d embargo; per horizon IS+OOS "
        "Newey-West |t| >= 2.0, retention >= 0.5 same sign, |IS mean "
        "IC| >= 0.03 and |OOS mean IC| >= 0.03; panel |Spearman| <= "
        "0.85; pooled dedup |Spearman| <= 0.85. Warm-up null."
    ),
    info_set="trade_imbalance_60s",
    inspiration=(
        "iter-003 R17B brief direction 4: new opposing-structure pair -- "
        "buy-side persistence vs sell-side persistence, constructed from "
        "signed extremity visits of z_300(trade_imbalance_60s)."
    ),
    compute=compute,
)
