"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_div_x_touchconc_extreme: unsupported premium (velocity AGAINST oir) while
the touch-concentration asymmetry is 1.5-sigma-extreme -- spoof-driven premium,
the strongest reversion candidate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
EXT = 1.5  # sigma threshold for an extreme touch-concentration regime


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
    """zv * |zo| gated on sign-divergence AND |zc| >= 1.5; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    div = (zv.sign() != zo.sign()).cast(pl.Float64)
    ext = (zc.abs() >= EXT).cast(pl.Float64)
    return part.select((zv * zo.abs() * div * ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_div_x_touchconc_extreme",
    mechanism=(
        "Spoof-driven premium: z_300(iopv_velocity) scaled by |z_300(oir)|, "
        "emitted ONLY when the premium drifts AGAINST the top-of-book (the "
        "round-8 divergence cell, which reverted) AND the touch-concentration "
        "asymmetry is simultaneously stretched beyond 1.5 sigma. An "
        "unsupported premium paired with an extreme one-sided stack at the "
        "executable level is the classic display-without-intent signature: "
        "the concentrated touch size is what makes the stale/thin-quote "
        "displacement VISIBLE, and extreme head-concentration is itself "
        "transient (round-8's 1.5-sigma revert cell) because posted size "
        "meant to look urgent is pulled, not executed. When the stack "
        "lifts, both the display and the displacement it propped up collapse "
        "together, so this double-tail subset is the strongest reversion "
        "candidate in the premium-touch joint space: value carries the "
        "velocity sign, prediction is NEGATIVE RankIC at 15-300s. Rows "
        "failing either gate are exactly zero."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 2: intersecting the round-8 premium-flow "
        "divergence cell with the round-8 touch-concentration extreme-revert "
        "cell (spoof-vs-real display hypothesis)."
    ),
    compute=compute,
)
