"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad:
cross-leg HYBRID fourth leg on the champion base -- the SUM of the
day-range-position velocity z and the premium velocity z enters as one
sign-and-weight leg, the term_accel_hybrid trick applied to legs.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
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


def compute(part: pl.DataFrame) -> pl.Series:
    """term * |zo| * |zof| * |zrv+zpv| gated on shared sign of the hybrid."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)           # envelope-travel velocity
    zpv = _z(pl.col("iopv_velocity"), W)          # premium velocity
    leg = zrv + zpv                               # anchor + arbitrage hybrid
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                         # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == leg.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * leg.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad",
    mechanism=(
        "Hybrid anchor-plus-arbitrage fourth leg: the round-13 champion "
        "term-structure base (propagation-speed slope gated on oir and "
        "ofi_15s) with the confirming leg being the SUM of two "
        "z-velocities -- the day-range-position velocity (anchored "
        "envelope travel) plus z_300(iopv_velocity) (ETF-vs-NAV drift) "
        "-- entering as ONE sign-and-weight leg, the term_accel_hybrid "
        "trick applied to legs. The two velocity readings come from "
        "independent sides of the market: the anchor family has been "
        "orthogonal to the book cluster since R1/R2, premium dynamics "
        "are the cross-market arbitrage axis. Their sum double-counts "
        "episodes where the print is simultaneously clearing envelope "
        "zones AND the NAV gap drifts the same way -- displacement with "
        "both a technical and a fundamental expression -- while mixed "
        "readings cancel toward the gate. Predicted positive RankIC at "
        "15-300s in the slope direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, iopv_velocity",
    inspiration=(
        "iter-003 R14A brief direction (c): cross-leg mixing -- "
        "rangeposvel + premiumvel hybrid fourth leg on the champion "
        "term-structure base (sum-of-velocities leg)."
    ),
    compute=compute,
)
