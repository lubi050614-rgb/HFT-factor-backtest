"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad: NEW fourth leg on the
term-structure quad base -- the propagation-speed slope (lead30 minus lead15)
gated on oir regime, ofi_15s flow AND z_300(iopv_velocity) all sharing the
slope sign, weighted by all three magnitudes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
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
    """term * |zo| * |zof| * |zpv| gated on all three sharing slope sign."""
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
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zpv.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * zpv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad",
    mechanism=(
        "Arbitrage-side confirmed propagation speed: the admitted "
        "term-structure quad base (lead30 minus lead15, the lag-surface "
        "slope of the reserve lead, gated on oir and ofi_15s sharing the "
        "slope sign) with the touch-concentration leg REPLACED by premium "
        "velocity z_300(iopv_velocity) as the fourth sign-and-weight leg. "
        "The slope measures how fast the reserve edge is being built or "
        "consumed as it propagates toward the present; when the "
        "ETF-vs-NAV gap is simultaneously drifting the same way, the "
        "propagation has an external expression that AP economics will "
        "accommodate rather than erase -- a cross-market corroboration no "
        "book-internal leg can supply. Coverage differs from the admitted "
        "touchconc quad, so the test is whether the arbitrage axis "
        "confirms episodes the display leg misses. Predicted positive "
        "RankIC at 15-300s in the slope direction; conflict rows zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): premium-family fourth leg on "
        "the admitted fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad "
        "base (R12, +0.1501 at 15s, t 25.7); leg swap to the "
        "premium_vel_x_oir_agree lineage axis."
    ),
    compute=compute,
)
