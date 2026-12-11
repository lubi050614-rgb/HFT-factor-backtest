"""Explore-lane prototype spec (iter-003 round 17, family R17B).

ti60_zext_fade_minus_persist_dur_150s: FADE x PERSIST regime DIFFERENCE on
the signed aggressor-imbalance base -- trailing-150s fade share MINUS
trailing-150s persist share of |z_300(trade_imbalance_60s)|, state-signed.
Ports the proven R16C template to a flow-direction base where NEITHER leg
exists in admitted form.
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
    """(fade_share150 - persist_share150) x (-sign(z)); state-signed."""
    zt = _z(pl.col("trade_imbalance_60s"), W)
    mag = zt.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(((fade_share - persist_share) * (-zt.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ti60_zext_fade_minus_persist_dur_150s",
    mechanism=(
        "Regime balance of extremity's two faces on the signed aggressor-"
        "imbalance base: the trailing-150s share of rows in the fade "
        "state (recent peak of |z_300(trade_imbalance_60s)| >= 1.5sigma "
        "now decayed by >= 1.0sigma) MINUS the trailing-150s share of "
        "rows in the persist state (|z_300| >= 1.5sigma), signed so fade "
        "dominance points OPPOSITE the current z-direction and persist "
        "dominance along it. This ports the PROVEN R16C difference "
        "template (touchconc champion IC -0.1654 t -14.90, true-"
        "replaced the fade leg at rho 0.956; ofi twin admitted) to a "
        "flow-DIRECTION base where NEITHER component exists in admitted "
        "form -- no ti60 fade and no ti60 persist carrier has ever been "
        "built, so the difference is a genuinely new regime balance, not "
        "a recombination. An aggressive-flow imbalance that spent the "
        "last two and a half minutes UNWINDING its own extremity rather "
        "than pressing it has exhausted the marginal takers on that "
        "side; the balance between spent-time shares reads the tipping "
        "point of the directional programme. Distinct from the up-minus-"
        "down persist sibling (which ignores fade and reads held-side "
        "balance): this carrier reads commit-vs-unwind regardless of "
        "side. Predicted sign follows the fade-dominance-reversal "
        "hypothesis; the gate accepts either sign. Dedup walls: panel "
        "trade_imbalance_60s, the persist/fade dur family, and the ti60 "
        "directional sibling. Gate: purged day-blocked walk-forward, 55d "
        "train / 10d OOS + 1d embargo; per horizon IS+OOS Newey-West "
        "|t| >= 2.0, retention >= 0.5 same sign, |IS mean IC| >= 0.03 "
        "and |OOS mean IC| >= 0.03; panel |Spearman| <= 0.85; pooled "
        "dedup |Spearman| <= 0.85. Warm-up null."
    ),
    info_set="trade_imbalance_60s",
    inspiration=(
        "iter-003 R17B brief direction 1: port the R16C fade-minus-"
        "persist DIFFERENCE template to a new flow-direction base "
        "(trade_imbalance_60s) at the 150s window."
    ),
    compute=compute,
)
