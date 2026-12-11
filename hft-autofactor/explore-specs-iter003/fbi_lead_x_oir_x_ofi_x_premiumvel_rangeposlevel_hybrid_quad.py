"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_x_oir_x_ofi_x_premiumvel_rangeposlevel_hybrid_quad: mirror
cross-hybrid fourth leg completing the premium x range-position hybrid
matrix -- the SUM of the premium VELOCITY z and the day-range-position
LEVEL z enters as one sign-and-weight leg.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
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
    """lead15 * |zo| * |zof| * |zpv+zrl| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)         # premium VELOCITY
    zrl = _z(_range_pos(), W)                    # range-position LEVEL
    leg = zpv + zrl                              # velocity x level cross
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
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
    name="fbi_lead_x_oir_x_ofi_x_premiumvel_rangeposlevel_hybrid_quad",
    mechanism=(
        "VELOCITY-x-LEVEL mirror cross-hybrid fourth leg on the "
        "single-lag base: the admitted 15s deep-lead gap gated on oir "
        "and ofi_15s with the confirming leg being the SUM of "
        "z_300(iopv_velocity) (gap drift) and z_300 of the day-range "
        "position LEVEL (envelope residency) as ONE sign-and-weight "
        "leg. This completes the premium x range-position hybrid "
        "matrix: vel+vel (the admitted rangepremiumvel hybrid), "
        "level+level and level+vel are its siblings in this batch; the "
        "mirror cross asks whether a gap actively DRIFTING in the lead "
        "direction while price HOLDS the same-side envelope zone -- "
        "motion with a settled technical anchor -- carries like the "
        "admitted vel+vel cell. R14 showed premiumvel survives only as "
        "a hybrid component, and rangeposlevel was live but weaker "
        "than its velocity sibling; summing the weak-slow with the "
        "fast axis tests whether the combination recovers the "
        "double-confirmation premium. Predicted positive RankIC at "
        "15-300s in the lead direction; conflict rows exactly zero. "
        "Dedup rho against the rangepremiumvel hybrid parent is the "
        "primary death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity, mid_px",
    inspiration=(
        "iter-003 R15A brief direction (c): LEVEL x LEVEL hybrid "
        "family -- mirror cross-hybrid premiumvel + rangeposlevel leg "
        "completing the hybrid matrix on the fbi_lead base."
    ),
    compute=compute,
)
