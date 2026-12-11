"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs: TRADE-PARTICIPATION lens
weighting of the wdi member of the regime DIFFERENCE -- trailing-60s fade
share MINUS persist share of |z_300(wdi)|, state-signed, weighted by
|z_300(large_trade_share_60s)|; the axis that won the R17 wdi watchlist
strike applied to the difference carrier.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 60s peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade60 - persist60) x (-sign(z)) x |z_300(participation)| on wdi."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zp = _z(pl.col("large_trade_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zw.sign()) * zp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs",
    mechanism=(
        "Participation-weighted depth regime balance: the admitted "
        "wdi_zext_fade_minus_persist_dur_60s carrier (trailing-60s fade "
        "share MINUS persist share of |z_300(wdi)|, signed so fade "
        "dominance points OPPOSITE the current z-direction) weighted by "
        "|z_300(large_trade_share_60s)|. The participation axis is "
        "proven alive precisely on THIS base's duration lineage: it "
        "supplied the R17 watchlist patricide on the wdi fade dur "
        "carrier (rho 0.9468), and the difference carrier is the "
        "stronger R17B template (the persist share is content the fade "
        "leg lacks, so the balance tips before either face alone "
        "registers it). A minute whose depth-weighted commit-vs-unwind "
        "ledger tips while large-print participation is ITSELF "
        "stretched is the displayed reserve being re-posted in step "
        "with program-level activity -- the reversal/continuation "
        "balance backed by the largest participants -- while the same "
        "tip on a participation-neutral tape is routine queue rotation "
        "the weight suppresses. Split: train 55d / OOS 10d + 1d "
        "embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Predicted NEGATIVE RankIC at 15-300s; dedup vs the "
        "unweighted wdi difference parent, the ltns batch sibling and "
        "the ltshare-weighted fade leg is the primary death channel. "
        "Warm-up null."
    ),
    info_set="wdi, large_trade_share_60s",
    inspiration=(
        "iter-003 R18B brief lineage direction 8: second lens on the "
        "wdi difference member -- the participation axis that won the "
        "R17 wdi fade dur watchlist strike."
    ),
    compute=compute,
)
