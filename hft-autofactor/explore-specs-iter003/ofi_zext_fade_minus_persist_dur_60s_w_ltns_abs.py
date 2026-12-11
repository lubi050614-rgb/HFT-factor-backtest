"""Explore-lane prototype spec (iter-003 round 18, family R18B).

ofi_zext_fade_minus_persist_dur_60s_w_ltns_abs: BLOCK-FLOW lens weighting of
the MARGINAL ofi member of the regime DIFFERENCE -- trailing-60s fade share
MINUS persist share of |z_300(ofi_15s)|, state-signed, weighted by
|z_300(large_trade_net_share_60s)|; lens weight may lift the t -6.51 / 3h
member or kill it cleanly -- both outcomes informative.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (fast balance)
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 60s peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(fade60 - persist60) x (-sign(z)) x |z_300(ltns)| on the ofi base."""
    zf = _z(pl.col("ofi_15s"), W)
    mag = zf.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zf.sign()) * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_minus_persist_dur_60s_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint conviction on the marginal executed-flow "
        "balance: the admitted ofi_zext_fade_minus_persist_dur_60s "
        "carrier (trailing-60s fade share MINUS persist share of "
        "|z_300(ofi_15s)|, state-signed -- the MARGINAL member of the "
        "R17B difference family at t -6.51 over three horizons) "
        "weighted by |z_300(large_trade_net_share_60s)|. The brief "
        "frames this as the informative probe: lens weighting may LIFT "
        "the marginal member past the |mean IC| floor -- aggressor-flow "
        "exhaustion whose one-minute balance tips while an unusual "
        "signed block footprint leans one way is the marginal takers "
        "being the big money leaving its own momentum, the costliest "
        "exhaustion regime -- or KILL it cleanly, confirming the ofi "
        "balance's edge was always thin at the fast clock. Either "
        "outcome resolves the lineage question; the touchconc twin's "
        "ltns version true-replaced its champion parent (rho 0.9035), "
        "so the lens increment is template-proven even if base-"
        "selective. Split: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. Criteria: RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<="
        "0.85; pooled dedup |Spearman|<=0.85. Predicted NEGATIVE "
        "RankIC at 15-300s under the fade-dominance-reversal "
        "convention; the |mean IC| floor on the marginal base and "
        "dedup vs the unweighted ofi parent are the primary death "
        "channels. Warm-up null."
    ),
    info_set="ofi_15s, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18B brief lineage direction 9: lens weighting of the "
        "marginal ofi member of the fade-minus-persist difference -- "
        "lift-or-kill probe, both outcomes informative."
    ),
    compute=compute,
)
