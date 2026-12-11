"""Explore-lane prototype spec (iter-003 R7, family R7B).

fullbook_imb_level_vel_div_15s: LEVEL-over-VELOCITY dominance ratio on the
full-book imbalance. z(level) divided by (1 + |z(15s z-velocity)|): fires when
the broad-book level is extreme but velocity has faded -- a stalled deep-book
tilt with no fresh large-order posting, about to mean-revert.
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


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """z / (1 + |z(dz)|): level-dominance over faded velocity.

    Denominator >= 1.0 so the ratio is bounded; maximal when level z is
    extreme while velocity z is near zero (motion stalled). Warm-up rows
    null.
    """
    z_e = _z(_fullbook_imb(), W)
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
    name="fullbook_imb_level_vel_div_15s",
    mechanism=(
        "Stalled broad-book extreme without fresh large-order motion: the z "
        "of the full-book imbalance level divided by (1 + |z of its 15s "
        "z-velocity|). The full-book imbalance sums the ENTIRE visible "
        "book, so its level measures the broadest queued-liquidity "
        "pressure. When this level z reads extreme but the velocity z has "
        "faded toward zero (denominator ~1), the deep-book tilt is STUCK "
        "at a stretched level with no active reposting -- the large "
        "resting orders that built the tilt have gone quiet. Deep-book "
        "tilt is built by patient institutional flows; when those flows "
        "stop refreshing (velocity ~0) while the level remains extreme, "
        "the stale queue is vulnerable to cancellation and consumption, "
        "producing slow mean reversion at 60-300s. When velocity IS "
        "extreme (denominator grows), the broad pressure is actively "
        "building -- continuation, not reversion -- so the ratio shrinks. "
        "Sign carried by the level. Distinct from the library "
        "fullbook_imb_zvel_div_15s (SUBTRACTION form z - z(dz): signed "
        "gap, symmetric in direction; HERE the DIVISION form is a bounded "
        "ratio maximal specifically when velocity is NEAR ZERO, isolating "
        "the stalled-extreme regime) and from oir_level_vel_div_15s "
        "(different base: oir is touch tilt, fullbook_imb is whole-book "
        "pressure with slower dynamics where stalled extremes may predict "
        "longer-horizon reversion)."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7-B family brief: level-over-velocity division on the "
        "full-book imbalance; deep-book stalled extremes should predict "
        "slow mean reversion."
    ),
    compute=compute,
)
