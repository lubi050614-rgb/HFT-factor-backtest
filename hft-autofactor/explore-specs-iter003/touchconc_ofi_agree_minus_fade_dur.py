"""Explore-lane prototype spec (iter-003 R18, family R18D).

touchconc_ofi_agree_minus_fade_dur: the explicit regime SWITCH factor on the
touch-conc base at the 60s clock -- trailing-60s signed mass of flow-CONFIRMED
extremity rows MINUS fade-state rows, each regime row signed by its own
agreement direction at occurrence (NOT the read-time z direction).
Differentiated twice from the R17B twin killed at rho 0.991 by
fade_minus_persist_dur_300s: the 60s window and the occurrence-direction
signing convention.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND signed-mass window
GATE = 1.5  # |z_300| extremity threshold (confirm state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 60s peak marking the fade state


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
    """mean60(agree rows x own dir) - mean60(fade rows x own dir)."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    mag = zc.abs()
    agree = ((mag >= GATE) & (zc.sign() == zf.sign())).fill_null(False)
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    # each regime row carries the extremity direction it had AT OCCURRENCE
    # (the common touch/ofi sign on agree rows = the agreement direction),
    # not the read-time sign that re-signs the whole window wholesale
    agree_mass = (agree.cast(pl.Float64) * zc.sign()).rolling_mean(
        window_size=W2, min_samples=W2
    )
    fade_mass = (fading.cast(pl.Float64) * zc.sign()).rolling_mean(
        window_size=W2, min_samples=W2
    )
    return part.select((agree_mass - fade_mass).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_agree_minus_fade_dur",
    mechanism=(
        "Explicit regime SWITCH reading at the 60s clock: the trailing-"
        "60s SIGNED MASS of flow-confirmed extremity rows (|z_300("
        "touch-concentration)| >= 1.5 AND z_300(ofi_15s) sharing the "
        "sign) MINUS the trailing-60s signed mass of fade rows (recent "
        "60s peak >= 1.5 sigma decayed by >= 1.0 sigma), with every "
        "regime row signed by its OWN extremity direction at "
        "occurrence -- on agree rows the common touch/ofi sign IS the "
        "agreement direction -- instead of the read-time z direction "
        "that re-signs the whole window wholesale. This is the "
        "negative-rho follow-through of R17's new pair (ofi_agree x "
        "fade at rho -0.792/-0.778): the ofi_agree and fade carriers "
        "are sign-opposite regime COUSINS, and their difference on a "
        "short clock reads commitment ROTATING into exhaustion within "
        "one minute. Two explicit differentiations from the R17B twin "
        "killed at rho 0.991 by fade_minus_persist_dur_300s: (1) the "
        "60s share/peak window vs 300s -- the rotation clock where "
        "the regime tip is sharpest; (2) the occurrence-direction "
        "signing convention -- a direction flip inside the window now "
        "leaves the old commitment mass signed by its own direction, "
        "so the balance measures the lifecycle ledger itself rather "
        "than the current sign applied to history. Positive balance = "
        "fresh arrival-validated commitment dominates decaying "
        "extremes; negative = exhaustion dominates. Split: train 55d / "
        "OOS 10d + 1d embargo, purged day-blocked walk-forward. "
        "Criteria: RankIC-primary: per horizon IS+OOS Newey-West |t|"
        ">=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS "
        "mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85. Predicted POSITIVE RankIC at 15-300s (the "
        "agree side carries the edge); the admitted 60s/150s/300s "
        "fade-minus-persist differences and the ofi-agree parent are "
        "the dedup walls. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R18D brief directions 6-8: negative-rho watchlist "
        "follow-through -- explicit regime switch factor, 60s window "
        "and signed-by-agree-direction convention differentiating the "
        "R17B twin killed by fade_minus_persist_300s."
    ),
    compute=compute,
)
