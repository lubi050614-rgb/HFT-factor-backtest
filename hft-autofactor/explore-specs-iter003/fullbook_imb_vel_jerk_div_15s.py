"""Explore-lane prototype spec (iter-003 R7, family R7B).

fullbook_imb_vel_jerk_div_15s: velocity-over-JERK dominance ratio on the
full-book imbalance. z(15s z-velocity) divided by (1 + |z(15s z-jerk)|): fires
when the broad-book velocity is extreme but the jerk has faded -- a coasting
deep-book tilt without curvature-break fuel.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity, acceleration, jerk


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
    """z(dz) / (1 + |z(d3z)|): velocity-dominance over faded jerk.

    Denominator >= 1.0 so the ratio is bounded; maximal when velocity z is
    extreme while jerk z is near zero (curvature break gone). Warm-up rows
    null.
    """
    z_e = _z(_fullbook_imb(), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    d3z_e = d2z_e - d2z_e.shift(LAG)
    tmp = part.select(
        dz_e.alias("_dz"), d3z_e.alias("_d3z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d3z"), W).alias("_zd3zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd3zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_vel_jerk_div_15s",
    mechanism=(
        "Broad-book velocity coasting without curvature-break fuel: the z "
        "of the 15s z-velocity of the full-book imbalance divided by "
        "(1 + |z of its 15s z-jerk|). The full-book imbalance (total_bid/"
        "ask_vol) sums the ENTIRE visible book, so its velocity measures "
        "the broadest queued-liquidity pressure change rate. When this "
        "velocity z reads extreme but the jerk z (3rd derivative = change "
        "of acceleration) has faded toward zero (denominator ~1), the "
        "deep-book tilt is coasting at an extreme velocity without any "
        "fresh curvature break -- the acceleration has gone flat, the "
        "broad pressure is untended, and the passive decel will let the "
        "book normalize. Deep-book tilt builds slowly (patient "
        "institutional flows), so a coasting velocity without jerk is "
        "especially diagnostic: the large-order reposting that built the "
        "tilt has stopped changing behavior. When jerk is active, a "
        "curvature break could reignite the flow, shrinking the ratio. "
        "Sign carried by velocity. Distinct from the admitted "
        "fullbook_imb_vel_accel_div_15s (acceleration in denominator: "
        "tests whether the 2nd derivative faded; jerk tests the 3rd "
        "derivative, a deeper exhaustion) and from oir_vel_jerk_div_15s "
        "(different base: oir is touch tilt, fullbook_imb is the whole-"
        "book pressure -- a different economic object with slower "
        "dynamics where jerk-fade may carry different signal)."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7-B family brief: velocity-over-jerk division on the "
        "full-book imbalance; the slow-building deep-book pressure should "
        "show clean jerk-fade exhaustion."
    ),
    compute=compute,
)
