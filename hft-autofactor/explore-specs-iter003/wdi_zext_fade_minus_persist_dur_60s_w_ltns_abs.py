"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_zext_fade_minus_persist_dur_60s_w_ltns_abs: BLOCK-FLOW lens weighting of
the wdi member of the regime DIFFERENCE (ret 1.50) -- trailing-60s fade
share MINUS persist share of |z_300(wdi)|, state-signed, weighted by
|z_300(large_trade_net_share_60s)|.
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
    """(fade60 - persist60) x (-sign(z)) x |z_300(ltns)| on the wdi base."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zw.sign()) * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_minus_persist_dur_60s_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint conviction on the depth-weighted regime "
        "balance: the admitted wdi_zext_fade_minus_persist_dur_60s "
        "carrier (trailing-60s fade share MINUS persist share of "
        "|z_300(wdi)|, signed so fade dominance points OPPOSITE the "
        "current z-direction -- the ret-1.50 wdi member of the R17B "
        "difference family) weighted by |z_300("
        "large_trade_net_share_60s)|. Lens weighting of the difference "
        "template is the proven upgrade path: on touchconc the ltns "
        "version true-replaced the R16C champion at rho 0.9035, and the "
        "wdi base keeps its own 60s sweet window (the 150s upgrade was "
        "swallowed by the 60s parent in R15 -- avoided). A one-minute "
        "depth-weighted tilt whose commit-vs-unwind ledger just tipped "
        "while an unusual signed block-trade footprint leans one way is "
        "the whole displayed reserve being re-posted against "
        "institutional flow -- the exhaustion/entry information carried "
        "BY the big prints rather than latent in queue rotation; the "
        "same tip on a footprint-neutral tape is churn the lens "
        "suppresses. Magnitude-weighted so both block directions "
        "amplify while the carrier keeps its state signing. Split: "
        "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward. Criteria: RankIC-primary: per horizon IS+OOS Newey-"
        "West |t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 "
        "and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85. Predicted NEGATIVE RankIC at 15-300s; dedup "
        "vs the unweighted wdi difference parent and the wdi fade legs "
        "is the primary death channel. Warm-up null."
    ),
    info_set="wdi, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18B brief lineage direction 7: lens weighting of the "
        "wdi member (ret 1.50) of the fade-minus-persist difference "
        "with the R16 champion ltns axis."
    ),
    compute=compute,
)
