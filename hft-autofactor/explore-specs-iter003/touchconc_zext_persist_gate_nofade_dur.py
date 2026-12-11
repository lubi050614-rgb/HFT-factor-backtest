"""Explore-lane prototype spec (iter-003 round 16, family R16C).

touchconc_zext_persist_gate_nofade_dur: PURE-PERSIST regime GATE -- rows
where the touch-conc extremity is ACTIVE (|z_300| >= 1.5) and NOT in the
fade state emit the persist carrier; all other rows emit exact 0.0.
Extremity still intact, no decay yet: the cleanest continuation regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z AND persist share window
W2 = 50     # 50 x 3s rows = 150s trailing peak window for the fade state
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
    """(persist-active AND NOT fading) x persist_share300 x sign(z)."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    pure = (extreme & ~fading).fill_null(False)
    ext_share = extreme.cast(pl.Float64).rolling_mean(window_size=W, min_samples=W)
    gated = pl.when(pure).then(ext_share).otherwise(pl.lit(0.0))
    return part.select((gated * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_gate_nofade_dur",
    mechanism=(
        "Pure-persist regime gate: the persist carrier (trailing-300s "
        "share of rows with |z_300(touch-concentration)| >= 1.5, signed "
        "by the current z-direction) emitted ONLY on rows where the "
        "extremity is active right now AND the fade state is INACTIVE -- "
        "no >= 1.0sigma decay from the 150s peak has set in -- with all "
        "other rows emitting exact 0.0. The R15 negative-rho discovery "
        "(fade_dur x persist_dur = -0.822) says the two states are the "
        "faces of one regime; separating the faces row-by-row, an "
        "extreme that is stretched AND still intact (never yet cracked) "
        "is the cleanest continuation regime: real interest re-posted at "
        "the executable price with no withdrawal in progress. Rows where "
        "extremity and decay coexist -- the topping-out state -- are "
        "suppressed to zero, as is the fade-only aftermath. Predicted "
        "positive RankIC at 15-300s; the gate concentrates the admitted "
        "persist carrier, so rho against touchconc_zext_persist_dur is "
        "the primary death channel, with the |mean IC| floor on the "
        "zero-inflated panel the second. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 2: regime gate -- "
        "persist-active AND fade-inactive rows emit the carrier, else 0."
    ),
    compute=compute,
)
