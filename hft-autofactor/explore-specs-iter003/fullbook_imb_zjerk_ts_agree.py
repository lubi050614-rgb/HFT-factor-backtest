"""Explore-lane prototype spec (iter-003 R7C, family R7C).

fullbook_imb_zjerk_ts_agree: timescale CONFIRMATION gate on fullbook_imb
z-jerk. The fast 15s z-jerk amplified by the slow 60s z-jerk magnitude,
ONLY when both point the same direction. Weighted by |z|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20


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
    """d3z15 * |d3z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(_fullbook_imb(), W)
    # Fast 15s ladder
    dz15 = z - z.shift(LAG15)
    d2z15 = dz15 - dz15.shift(LAG15)
    d3z15 = d2z15 - d2z15.shift(LAG15)
    # Slow 60s ladder
    dz60 = z - z.shift(LAG60)
    d2z60 = dz60 - dz60.shift(LAG60)
    d3z60 = d2z60 - d2z60.shift(LAG60)
    agree = (d3z15.sign() == d3z60.sign()).cast(pl.Float64)
    return part.select((d3z15 * d3z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zjerk_ts_agree",
    mechanism=(
        "Timescale-confirmation jerk on the full-book imbalance: the fast "
        "15s z-jerk of z_300(fullbook_imb), amplified by the slow 60s "
        "z-jerk magnitude, emitted ONLY when both jerks point the same "
        "direction. The full-book imbalance is the WIDEST book imbalance "
        "(total bid vs ask volume across the entire visible depth), so "
        "its regime reflects aggregate passive liquidity positioning. "
        "When both the 15s and 60s jerk confirm a curvature break in the "
        "same direction against a stretched full-book regime (high |z|), "
        "the consensus marks a multi-horizon regime break in aggregate "
        "liquidity provision -- the broad quoting programs changed "
        "behavior at both the 15-second and 60-second cadences "
        "simultaneously. This is economically distinct from the oir "
        "variant: full-book curvature breaks reflect deeper-liquidity "
        "repositioning that the touch alone cannot see. Rows where the "
        "two timescales disagree are exactly zero."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7C family brief: jerk ts_agree applied to fullbook_imb "
        "to capture cross-timescale curvature-break confirmation in "
        "aggregate liquidity positioning, a distinct economic dimension "
        "from the touch."
    ),
    compute=compute,
)
