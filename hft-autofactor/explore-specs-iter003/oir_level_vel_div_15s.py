"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_level_vel_div_15s: LEVEL-over-VELOCITY dominance ratio on the top-of-book
imbalance. z(level) divided by (1 + |z(15s z-velocity)|): fires when the level
is extreme but the velocity has faded -- a stalled/frozen touch regime stuck
at an extreme with no fresh quoting motion, about to mean-revert.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z / (1 + |z(dz)|): level-dominance over faded velocity.

    Denominator >= 1.0 so the ratio is bounded; maximal when level z is
    extreme while velocity z is near zero (motion stalled). Warm-up rows
    null.
    """
    z_e = _z(pl.col("oir"), W)
    dz_e = z_e - z_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"), dz_e.alias("_dz")
    )
    tmp = tmp.select(
        pl.col("_z"),
        _z(pl.col("_dz"), W).alias("_zdzz"),
    )
    return tmp.select(
        (pl.col("_z") / (1.0 + pl.col("_zdzz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_level_vel_div_15s",
    mechanism=(
        "Stalled touch-regime extreme without fresh quoting motion: the z "
        "of the oir level divided by (1 + |z of its 15s z-velocity|). When "
        "the touch-tilt level z reads extreme but the velocity z has "
        "faded toward zero (denominator ~1), the best-quote imbalance is "
        "STUCK at a stretched level with no active reposting -- a frozen "
        "extreme where market makers have stopped rebuilding the tilted "
        "side. A stalled extreme has no momentum fuel to sustain it: the "
        "queue tilt will normalize as stale orders get canceled or "
        "consumed, producing mean reversion at 15-60s. When the velocity "
        "IS extreme (denominator grows), the level is being actively "
        "pushed -- a continuation regime, not reversion -- so the ratio "
        "shrinks, correctly demoting still-fueled levels. Sign carried by "
        "the level. Distinct from the library oir_zvel_div_15s "
        "(SUBTRACTION form z - z(dz): that measures the signed gap "
        "between level and velocity stretch, which is symmetric in "
        "direction; HERE the DIVISION form is a bounded ratio that is "
        "maximal specifically when velocity is NEAR ZERO -- isolating the "
        "'stalled extreme' regime, a different economic question than the "
        "signed level-minus-velocity gap) and from a bare oir level-z "
        "(which cannot distinguish stalled extremes from actively-pushed "
        "ones)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: level-over-velocity division -- the "
        "level outpacing its own velocity, isolating stalled/frozen "
        "extremes primed for mean reversion."
    ),
    compute=compute,
)
