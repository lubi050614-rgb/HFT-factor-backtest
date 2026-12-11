"""Explore-lane prototype spec (iter-003 R7, family R7B).

microprice_dev_level_vel_div_15s: LEVEL-over-VELOCITY dominance ratio on the
microprice deviation. z(level) divided by (1 + |z(15s z-velocity)|): fires when
the fair-value-lead level is extreme but velocity has faded -- a stale
microprice deviation frozen at an extreme with no fresh queue-reweighting
motion, about to snap back.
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
    z_e = _z(pl.col("microprice_dev"), W)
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
    name="microprice_dev_level_vel_div_15s",
    mechanism=(
        "Stalled fair-value-lead extreme without fresh queue motion: the z "
        "of the microprice_dev level divided by (1 + |z of its 15s "
        "z-velocity|). microprice_dev (micro minus mid, bps) is the "
        "queue-weighted fair-value lead: it moves when the heavy side of "
        "the book shifts. When this level z reads extreme but the velocity "
        "z has faded toward zero (denominator ~1), the microprice "
        "deviation is FROZEN at a stretched level with no active queue "
        "reweighting -- the imbalance that pushed the microprice has gone "
        "stale. A stale microprice deviation is a lagging fair-value "
        "estimate: the mid will catch up not through further microprice "
        "motion but through book normalization, snapping the deviation "
        "back toward zero at 15-60s. When velocity IS extreme (denominator "
        "grows), the lead is actively rebuilding -- the deviation is "
        "informative and price will follow -- so the ratio shrinks, "
        "demoting the still-informative regime. Sign carried by the level. "
        "Distinct from oir_level_vel_div_15s and "
        "fullbook_imb_level_vel_div_15s (different bases: oir is touch "
        "tilt, fullbook is whole-book pressure; microprice_dev is the "
        "queue-weighted FAIR-VALUE LEAD, a different economic object "
        "whose stalled extremes predict mid-catching-up rather than "
        "queue normalization) and from microprice_dev_z_300s (pure level "
        "z, which cannot distinguish stalled from actively-pushed "
        "deviations)."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7-B family brief: level-over-velocity division on the "
        "microprice deviation; a frozen microprice lead should predict "
        "snap-back as the mid catches up."
    ),
    compute=compute,
)
