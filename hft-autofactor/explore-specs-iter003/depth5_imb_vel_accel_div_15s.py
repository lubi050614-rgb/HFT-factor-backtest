"""Explore-lane prototype spec (iter-003 R7, family R7B).

depth5_imb_vel_accel_div_15s: velocity-over-acceleration DOMINANCE ratio on
the UNWEIGHTED top-5 depth imbalance. z(15s z-velocity) divided by
(1 + |z(15s z-accel)|): fires when the visible-stack rebuild velocity is
extreme but its acceleration has faded -- an overextended depth tilt about
to exhaust.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _depth5_imb() -> pl.Expr:
    """Flat-weighted (depth_bid5 - depth_ask5) / (sum)."""
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    den = db + da
    return (
        pl.when(den > 0.0)
        .then((db - da) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """z(dz) / (1 + |z(d2z)|): velocity-dominance over faded acceleration.

    Denominator >= 1.0 so the ratio is bounded and never blows up; it is
    maximal when the velocity z is extreme while the acceleration z is near
    zero (curvature gone). Warm-up rows null.
    """
    z_e = _z(_depth5_imb(), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"), dz_e.alias("_dz"), d2z_e.alias("_d2z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="depth5_imb_vel_accel_div_15s",
    mechanism=(
        "Visible-stack overextension vs its curvature fuel: the z of the "
        "15s z-velocity of the flat-weighted top-5 depth imbalance divided "
        "by (1 + |z of its 15s z-acceleration|). The base deliberately "
        "differs from the engine's wdi (which applies exp(-k/2) level "
        "weights): the flat-weighted top-5 ratio is proportionally more "
        "sensitive to level 3-5 queue fills and pulls, i.e. to the outer "
        "visible stack where larger resting orders sit. When the velocity "
        "of this broader visible-depth regime reads extreme but "
        "acceleration has faded toward zero (denominator ~1), the stack "
        "rebuild is running ahead of its curvature fuel -- a decisive "
        "depth reposting that has lost its intensification, about to "
        "exhaust and revert; when acceleration remains strong, the "
        "denominator grows and SHRINKS the ratio, demoting the still-"
        "fueled moves. Sign carried by velocity. Distinct from the "
        "admitted oir_vel_accel_div_15s and fullbook_imb_vel_accel_div_15s "
        "(different economic input: touch tilt and WHOLE-book imbalance "
        "respectively; the flat-weighted top-5 captures the OUTER visible "
        "stack that neither the best-quote oir nor the full-book totals "
        "isolate) and from depth5_imb_zvel_extreme_15s (level x velocity "
        "product, which amplifies co-intensification)."
    ),
    info_set="depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R7-B family brief: velocity/acceleration division on the "
        "flat-weighted top-5 depth imbalance; the outer visible stack "
        "provides a depth signal distinct from both touch and full-book."
    ),
    compute=compute,
)
