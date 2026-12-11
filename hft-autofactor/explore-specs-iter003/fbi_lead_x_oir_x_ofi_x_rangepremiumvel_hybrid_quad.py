"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad: cross-leg HYBRID fourth
leg on the single-lag base -- the SUM of the day-range-position velocity z
and the premium velocity z enters as one sign-and-weight leg.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
LEAD = 5     # 5 x 3s rows = 15s lead/lag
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
    """lead15 * |zo| * |zof| * |zrv+zpv| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)           # envelope-travel velocity
    zpv = _z(pl.col("iopv_velocity"), W)          # premium velocity
    leg = zrv + zpv                               # anchor + arbitrage hybrid
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == leg.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * leg.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad",
    mechanism=(
        "Hybrid anchor-plus-arbitrage fourth leg on the single-lag base: "
        "the admitted 15s deep-lead gap gated on oir and ofi_15s with "
        "the confirming leg being the SUM of the day-range-position "
        "velocity z and z_300(iopv_velocity) as ONE sign-and-weight leg. "
        "Relative to the pure-premiumvel cell (R13A admission) this leg "
        "adds the anchored-envelope travel reading; relative to the pure "
        "rangeposvel cell it adds the arbitrage-side reading -- the "
        "hybrid fires when BOTH the print is clearing day-range zones "
        "and the NAV gap drifts in the lead direction, i.e. displacement "
        "with a technical and a fundamental expression at once. Mixed "
        "leg readings cancel toward the gate. Predicted positive RankIC "
        "at 15-300s in the lead direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, iopv_velocity",
    inspiration=(
        "iter-003 R14A brief direction (c): cross-leg mixing -- "
        "rangeposvel + premiumvel hybrid fourth leg on the single-lag "
        "fbi_lead base."
    ),
    compute=compute,
)
