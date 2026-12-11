"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_x_oir_x_ofi_x_rangeposvel_quad: NEW fourth leg on the quad base --
the 15s velocity of the day-range position (z-scored) as the fourth
sign-and-weight leg: the 15s deep-lead gap gated on oir, ofi_15s and
anchored-envelope travel all pointing the same way.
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
    """lead15 * |zo| * |zof| * |zrv| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)          # envelope-travel velocity
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrv.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zrv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel_quad",
    mechanism=(
        "Anchor-confirmed reserve lead: the champion-triple base (15s "
        "deep-lead gap gated on oir regime and ofi_15s flow, weighted by "
        "both magnitudes) with a fourth leg from the day-anchor family -- "
        "the z-scored 15s velocity of mid's position inside the intraday "
        "high-low envelope must share the lead sign, with its magnitude "
        "entering the weight. The range-position anchor family has been "
        "independent of the book-imbalance cluster since R1/R2; when "
        "reserves lead, regime and flow agree AND price is actively "
        "travelling through the anchored day range in the same direction, "
        "the move is a confirmed envelope breakout rather than mid-range "
        "churn -- stop-zone clearance with queued fuel behind it. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): range_pos-family fourth leg "
        "replacing touchconc on the fbi_lead x oir x ofi base; anchor "
        "independence lesson from the mid_day_range_pos / "
        "range_pos_vel_x_oir_x_touchzvel_triple_15s admissions."
    ),
    compute=compute,
)
