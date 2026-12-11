"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_ofi_mismatch_recency_dur: recency-weighted resting-vs-live mismatch
duration -- the trailing-300s oir/ofi sign-mismatch share with a QUADRATIC
ramp weight toward the present, signed by the live order flow.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x quadratically recency-weighted mismatch share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    idx = (pl.col("ts_ms").cum_count() - 1).cast(pl.Float64)
    # weight of row s in the window ending at t is (s - (t - W))^2: a
    # quadratic ramp 1..W^2 that concentrates on the newest rows; expand
    # (s - c)^2 = s^2 - 2 c s + c^2 with c = idx - W into rolling moments
    c = idx - W
    mm_sum = mm.rolling_sum(window_size=W, min_samples=W)
    m1 = (mm * idx).rolling_sum(window_size=W, min_samples=W)
    m2 = (mm * idx * idx).rolling_sum(window_size=W, min_samples=W)
    weighted = m2 - 2.0 * c * m1 + c * c * mm_sum
    share = weighted / (W * (W + 1) * (2 * W + 1) / 6.0)
    return part.select((share * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_recency_dur",
    mechanism=(
        "Recency-concentrated stale-quotes regime: the same resting-vs-live "
        "sign-mismatch indicator as the admitted oir_ofi_mismatch_dur (oir "
        "z-sign vs ofi_15s z-sign), but the trailing-300s share is weighted "
        "with a QUADRATIC ramp (weight 1 on the oldest row, 10000 on the "
        "newest) instead of uniformly. Recent disagreement therefore "
        "dominates the average -- roughly the newest third of the window "
        "carries three quarters of the weight -- turning the series into a "
        "measure of how much the mismatch regime is CURRENTLY in force "
        "rather than how much of the window it occupied. A mismatch that is "
        "fresh and ongoing is live stale-quote pressure resolving toward the "
        "order stream now; one that only filled the early window is already "
        "resolved history. Value keeps the ofi sign. Predicted positive "
        "RankIC, strongest at 15-300s where recency matters most; warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, ts_ms",
    inspiration=(
        "iter-003 R11B direction 2/5: recency-weighted duration shares of "
        "the admitted round-10 resting-vs-live pair oir_ofi_mismatch_dur -- "
        "recent disagreement counts quadratically more than stale window "
        "history."
    ),
    compute=compute,
)
