"""Explore-lane prototype spec (iter-003 R7C, family R7C).

fullbook_imb_zjerk_flataccel_cond_15s: flat-acceleration-CONDITIONAL jerk
on the full-book imbalance. d3z * |z| * (1/(1 + |z(d2z)|)) -- amplifies
jerk when the full-book imbalance acceleration is flat, suppresses when
extreme.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null if no book volume."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d3z * |z| * (1/(1 + |z(d2z)|)) -- jerk amplified when accel is flat.

    Warm-up rows null (z warm-up propagates through three shifts; the
    double-z on d2z adds another W rows of warm-up).
    """
    z = _z(_fullbook_imb(), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    z_d2z = _z(d2z, W)           # z-score of acceleration itself (double-z)
    soft_factor = 1.0 / (1.0 + z_d2z.abs())
    return part.select((d3z * z.abs() * soft_factor).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zjerk_flataccel_cond_15s",
    mechanism=(
        "Flat-acceleration-conditional jerk on the full-book imbalance: the "
        "15s jerk of z_300(fullbook_imb) weighted by |z| and by the soft "
        "factor 1/(1+|z(d2z)|) that amplifies jerk when the full-book "
        "acceleration is flat and suppresses it when extreme. fullbook_imb "
        "is the WIDEST book imbalance (total bid vs ask volume across the "
        "entire visible depth), so its regime reflects aggregate passive "
        "liquidity positioning -- not just the touch or top-5. The jerk "
        "captures abrupt curvature breaks in this aggregate positioning; "
        "conditioning on flat-accel isolates the rows where the full-book "
        "regime was smoothly evolving and JUST broke cadence -- the "
        "moments where the broad liquidity regime switched direction "
        "without warning. These are precisely the rows where z-accel "
        "(which dominates when acceleration is extreme) carries no "
        "information, so the conditional variant is orthogonal to the "
        "admitted fullbook_imb_zaccel_extreme and fullbook_imb_zjerk_extreme "
        "factors. Weighted by |z| so the break matters only when the "
        "full-book regime is already stretched."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7C family brief: the flat-accel conditional is the "
        "de-correlator for jerk vs z-accel; applied to fullbook_imb "
        "because the full-book imbalance is a distinct economic dimension "
        "from the touch (oir) and carries broader liquidity-regime info."
    ),
    compute=compute,
)
