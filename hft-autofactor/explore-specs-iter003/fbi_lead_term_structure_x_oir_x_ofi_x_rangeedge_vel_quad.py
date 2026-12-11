"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangeedge_vel_quad: alternative
rangepos transform -- edge-weighted envelope travel, the velocity of the
signed squared offset (pos-0.5)|pos-0.5|, so motion near the envelope edges
is upweighted and mid-range churn is damped.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / transform diff
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def _edge_weighted_pos() -> pl.Expr:
    """Signed squared offset (pos-0.5)|pos-0.5|.

    Its 3-row velocity is 2|pos-0.5| x (velocity of pos): plain envelope
    travel reweighted by distance from range center, so moves near the
    envelope edges count more and mid-range moves are damped.
    """
    pos = _range_pos()
    off = pos - 0.5
    return off * off.abs()


def compute(part: pl.DataFrame) -> pl.Series:
    """term * |zo| * |zof| * |zew| gated on slope and edge-vel sharing sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zew = _z(_edge_weighted_pos().diff(VEL), W)   # edge-weighted travel vel
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                         # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zew.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * zew.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangeedge_vel_quad",
    mechanism=(
        "Edge-weighted envelope travel: the round-13 champion "
        "term-structure base whose fourth leg is the z-scored 15s "
        "velocity of the SIGNED SQUARED range offset (pos-0.5)|pos-0.5| "
        "instead of the plain position. The derivative equals "
        "2|pos-0.5| x (plain range-position velocity): identical in sign "
        "to plain travel but reweighted by distance from range center -- "
        "motion near the envelope edges (stop-zone clearance, breakout "
        "pressure) is amplified while identical motion near mid-range is "
        "damped. The |pos-0.5| dynamics are different information from "
        "the raw signed velocity: this leg fires only when the traversal "
        "is happening where it matters, at the anchored extremes, with "
        "the reserves still steepening in the same direction. Predicted "
        "positive RankIC at 15-300s in the slope direction; conflict "
        "rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (d): distance-to-envelope-edge "
        "transform -- |pos-0.5|-weighted travel velocity as the fourth "
        "leg on the champion term-structure base."
    ),
    compute=compute,
)
