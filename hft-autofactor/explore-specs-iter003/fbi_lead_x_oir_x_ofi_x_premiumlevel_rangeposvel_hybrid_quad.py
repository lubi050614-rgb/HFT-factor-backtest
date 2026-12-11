"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposvel_hybrid_quad: cross-hybrid
fourth leg -- the SUM of the premium LEVEL z and the day-range-position
VELOCITY z enters as one sign-and-weight leg (state x motion cross).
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
    """lead15 * |zo| * |zof| * |zp+zrv| gated on shared hybrid sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)           # premium LEVEL (state)
    zrv = _z(_range_pos().diff(VEL), W)          # envelope-travel VELOCITY
    leg = zp + zrv                               # level x velocity cross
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
    name="fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposvel_hybrid_quad",
    mechanism=(
        "LEVEL-x-VELOCITY cross-hybrid fourth leg on the single-lag "
        "base: the admitted 15s deep-lead gap gated on oir and ofi_15s "
        "with the confirming leg being the SUM of z_300(iopv_premium) "
        "(the stretched gap STATE) and the day-range-position VELOCITY "
        "z (envelope travel) as ONE sign-and-weight leg. The admitted "
        "rangepremiumvel hybrid mixed two fast/velocity readings "
        "(range-pos velocity + premium velocity); this cell crosses a "
        "SLOW state axis with a FAST motion axis. The hybrid fires when "
        "the gap is ALREADY stretched in the lead direction AND price "
        "is actively travelling through the same-side anchored envelope "
        "-- a displacement that is both fundamental (NAV gap) and "
        "technical (range traversal) at once; a stretched-but-static or "
        "travelling-but-unstretched reading cancels toward the gate. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero. Dedup rho against the "
        "rangepremiumvel hybrid and premiumlevel quad parents is the "
        "primary death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, mid_px",
    inspiration=(
        "iter-003 R15A brief direction (c): LEVEL x LEVEL hybrid "
        "family -- premiumlevel + rangeposvel cross-hybrid leg on the "
        "fbi_lead base."
    ),
    compute=compute,
)
