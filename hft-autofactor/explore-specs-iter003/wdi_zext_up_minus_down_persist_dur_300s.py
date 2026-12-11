"""Explore-lane prototype spec (iter-003 round 17, family R17B).

wdi_zext_up_minus_down_persist_dur_300s: directional extremity-persistence
balance on the DEPTH-WEIGHTED book base -- trailing-300s share of rows where
z_300(wdi) sits at a bid-heavy extreme (>= +1.5sigma) MINUS the share at an
ask-heavy extreme (<= -1.5sigma). The book-side twin of the ti60 directional
balance: which side's deep tilt has been HELD, not merely visited.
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
    zw = _z(pl.col("wdi"), W)
    up = (zw >= GATE).fill_null(False).cast(pl.Float64)
    down = (zw <= -GATE).fill_null(False).cast(pl.Float64)
    up_share = up.rolling_mean(window_size=W, min_samples=W)
    down_share = down.rolling_mean(window_size=W, min_samples=W)
    return part.select((up_share - down_share).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_up_minus_down_persist_dur_300s",
    mechanism=(
        "Directional commitment balance of the depth-weighted book "
        "regime: the trailing-300s share of rows where z_300(wdi) >= "
        "+1.5sigma (bid-heavy extremity held) MINUS the share where it "
        "<= -1.5sigma (ask-heavy extremity held). The book-side twin of "
        "the ti60 directional balance, completing the brief's buy-vs-"
        "sell persistence opposing pair across the two signed regime "
        "columns (executed flow vs displayed reserve). wdi's extremity "
        "visits are the whole displayed book leaning hard one way; "
        "HOLDING such a lean for minutes is quoters repeatedly re-posting "
        "a one-sided reserve -- deliberate inventory commitment -- "
        "while a window that held neither extreme is a balanced two-"
        "sided market. The NET held balance predicts drift toward the "
        "held side (continuation convention of the persist family). Not "
        "a complement pair -- sub-extreme windows belong to neither "
        "state -- so the difference leaves residual regime content, and "
        "extremity gating plus the duration transform bounds rank "
        "correlation with panel wdi and with the oir proxy. Distinct "
        "from the wdi fade-minus-persist siblings (commit-vs-unwind, "
        "any-side): this carrier reads WHICH SIDE was held. Predicted "
        "POSITIVE RankIC at 15-900s; the gate accepts either sign. "
        "Dedup walls: panel wdi, the admitted wdi fade legs, and the "
        "ti60 directional sibling. Gate: purged day-blocked walk-"
        "forward, 55d train / 10d OOS + 1d embargo; per horizon IS+OOS "
        "Newey-West |t| >= 2.0, retention >= 0.5 same sign, |IS mean "
        "IC| >= 0.03 and |OOS mean IC| >= 0.03; panel |Spearman| <= "
        "0.85; pooled dedup |Spearman| <= 0.85. Warm-up null."
    ),
    info_set="wdi",
    inspiration=(
        "iter-003 R17B brief direction 4: buy-side persistence vs sell-"
        "side persistence opposing pair, book-side base -- signed "
        "extremity visits of z_300(wdi)."
    ),
    compute=compute,
)
