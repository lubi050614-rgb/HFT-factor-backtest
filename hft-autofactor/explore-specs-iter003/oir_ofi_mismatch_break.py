"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_ofi_mismatch_break: mismatch-RESOLUTION event -- emitted when the
oir-vs-ofi mismatch share FELL by >= 0.15 over the last 60s (the layers just
snapped into agreement); value = size of the fall x sign(current ofi z).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mismatch share
DC = 20      # 20 x 3s rows = 60s change lookback on the mismatch share
BREAK = 0.15  # minimum 60s fall to qualify as a break (near the DC/W = 0.2 cap)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """fall-in-mismatch x ofi sign, gated on fall>=0.15; non-event rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    fall = share.shift(DC) - share  # positive when the share FELL over 60s
    gate = (fall >= BREAK).cast(pl.Float64)
    return part.select((fall * zf.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_break",
    mechanism=(
        "Mismatch-resolution breakout event: emitted only when the oir-vs-ofi "
        "mismatch share FELL by at least 0.15 over the last 60s -- the resting "
        "book and live order flow just snapped from sustained dissonance into "
        "agreement -- with value = size of the fall x sign(current ofi z); "
        "non-event rows are exactly 0.0. The 0.15 threshold is set just below "
        "the geometric maximum a 60s change of a 300s rolling share can attain "
        "(diff(20) of a 100-row mean is capped at 20/100 = 0.20), so firing "
        "means a near-total collapse of the disagreement within a minute -- a "
        "genuine snap, not drift. A rapid collapse of the mismatch share means "
        "the stale resting quotes have been repriced to match live flow, i.e. the "
        "two layers converged after minutes apart. That convergence is a breakout "
        "confirmation: the direction live flow was pulling (which the stale book "
        "had been resisting) is now validated by the book catching up, so "
        "continuation in the flow direction follows. This is the event/level "
        "counterpart to oir_ofi_mismatch_dur_vel (the smooth 60s change): instead "
        "of the signed change every row, this isolates only large, discrete "
        "resolution events and scales them by their magnitude. Predicted POSITIVE "
        "RankIC. Warm-up null; non-break rows exactly zero."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: mismatch-resolution event form of the "
        "resting-vs-live duration -- large 60s FALLS in the mismatch share as "
        "breakout confirmations, sized by the fall and signed by live flow."
    ),
    compute=compute,
)
