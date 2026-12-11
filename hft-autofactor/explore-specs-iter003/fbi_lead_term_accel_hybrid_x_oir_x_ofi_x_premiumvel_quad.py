"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_premiumvel_quad: alternative
composition -- the kinematic hybrid base (term-structure slope plus building
acceleration) with the premium-velocity fourth leg: gated on oir, ofi_15s
and z_300(iopv_velocity) sharing the hybrid sign, weighted by all three.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / accel differencing
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag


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


def compute(part: pl.DataFrame) -> pl.Series:
    """(term + accel) * |zo| * |zof| * |zpv| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    acc = _z(lead15.diff(VEL), W)                   # building acceleration
    hybrid = term + acc                             # two kinematic readings
    agree = (
        (hybrid.sign() == zo.sign())
        & (hybrid.sign() == zof.sign())
        & (hybrid.sign() == zpv.sign())
    ).cast(pl.Float64)
    return part.select(
        (hybrid * zo.abs() * zof.abs() * zpv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_premiumvel_quad",
    mechanism=(
        "Cross-market confirmation of the kinematic hybrid: the "
        "term-plus-acceleration hybrid base (slope across lags summed "
        "with curvature across time -- programs both steepening and "
        "accelerating) gated on the oir regime, the z_300(ofi_15s) flow "
        "AND the premium velocity z_300(iopv_velocity) sharing the "
        "hybrid sign, weighted by all three magnitudes. When a reserve "
        "program is kinematically building on BOTH derivatives while the "
        "ETF-vs-NAV gap drifts the same way, the episode has book-side "
        "momentum and arbitrage-side expression at once -- the "
        "creation/redemption leg is slow to absorb, so continuation "
        "follows. This is the double-derivative base crossed with the "
        "external axis, the maximally-differentiated cell of the R13A "
        "grid; coverage is low, so per-row conviction must carry it "
        "under the new |mean IC| >= 0.03 floor. Predicted positive "
        "RankIC at 15-300s in the hybrid direction."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R13A brief directions (a)+(c) combined: term_structure "
        "x accel hybrid base with the premium-velocity fourth leg, the "
        "other best fourth leg from R12's touchconc payoff."
    ),
    compute=compute,
)
