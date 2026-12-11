"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_rangeposvel_quad: the rangeposvel
leg ported onto the KINEMATIC HYBRID base (term-structure slope plus
building acceleration) -- anchored-envelope travel confirming the doubly-
differentiated program.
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
    """(term + accel) * |zo| * |zof| * |zrv| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)             # envelope-travel velocity
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)   # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)   # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    acc = _z(lead15.diff(VEL), W)                   # building acceleration
    hybrid = term + acc                             # two kinematic readings
    agree = (
        (hybrid.sign() == zo.sign())
        & (hybrid.sign() == zof.sign())
        & (hybrid.sign() == zrv.sign())
    ).cast(pl.Float64)
    return part.select(
        (hybrid * zo.abs() * zof.abs() * zrv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_rangeposvel_quad",
    mechanism=(
        "Anchor leg on the kinematic hybrid base: the term_accel_hybrid "
        "base (lag-surface slope SUMMED with the 15s building "
        "acceleration of the deep lead -- programs both steepening "
        "across lags and compounding right now) gated on oir, ofi_15s "
        "AND the z-scored 15s day-range-position velocity sharing the "
        "hybrid sign, weighted by all three magnitudes. The admitted "
        "touchconc version of this quad nests near the touch family; "
        "replacing the display leg with the near-orthogonal anchor leg "
        "asks whether a doubly-differentiated reserve program whose "
        "price expression is simultaneously clearing anchored envelope "
        "zones shifts coverage away from both the touchconc hybrid quad "
        "and the single-kinematic rangeposvel quads. Predicted positive "
        "RankIC at 15-300s in the hybrid direction; conflict rows "
        "exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (c): cross-leg mixing -- the "
        "rangeposvel leg on the term_accel_hybrid base, mirror of the "
        "admitted touchconc hybrid quad."
    ),
    compute=compute,
)
