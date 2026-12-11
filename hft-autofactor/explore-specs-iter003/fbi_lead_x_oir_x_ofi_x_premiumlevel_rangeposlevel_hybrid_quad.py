"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposlevel_hybrid_quad: LEVEL+LEVEL
hybrid fourth leg -- the SUM of the premium LEVEL z and the day-range
POSITION LEVEL z enters as one sign-and-weight leg (the rangepremiumvel
hybrid was vel+vel; level+level is untested).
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
    """lead15 * |zo| * |zof| * |zp+zrl| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)           # premium LEVEL
    zrl = _z(_range_pos(), W)                    # range-position LEVEL
    leg = zp + zrl                               # level + level hybrid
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
    name="fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposlevel_hybrid_quad",
    mechanism=(
        "LEVEL+LEVEL hybrid fourth leg on the single-lag base: the "
        "admitted 15s deep-lead gap gated on oir and ofi_15s with the "
        "confirming leg being the SUM of z_300(iopv_premium) (the "
        "stretched ETF-vs-NAV gap level) and z_300 of the day-range "
        "position level (mid's residency in the anchored envelope) as "
        "ONE sign-and-weight leg. R14 established LEVEL as the richest "
        "premium representation (11 admissions, main chain zero dedup "
        "deaths) and the rangepremiumvel hybrid showed a cross-axis "
        "sum beats the pure premiumvel leg; but that hybrid was "
        "vel+vel -- level+level is untested. Two slow state readings "
        "summed double-count rows where the gap is stretched AND price "
        "already resides in the same-side envelope zone -- a breakout "
        "position built and held, the most AP-absorption-backed "
        "configuration -- while mixed readings cancel toward the gate. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero. Dedup rho against the "
        "premiumlevel quad parent is the primary death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, mid_px",
    inspiration=(
        "iter-003 R15A brief direction (c): LEVEL x LEVEL hybrid "
        "fourth legs -- premiumlevel + rangeposlevel same-leg hybrid "
        "quad on the fbi_lead base."
    ),
    compute=compute,
)
