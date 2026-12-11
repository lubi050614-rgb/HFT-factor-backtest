"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs:
conviction-weighting port of the round-13 champion -- the term-structure
rangeposvel quad multiplied once more by |z_300(quoted_spread_ticks)|,
concentrating the signal in unusual liquidity states.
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
    """term quad further scaled by |z_300(quoted_spread_ticks)|."""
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
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zrv.sign())
    ).cast(pl.Float64)
    quad = term * zo.abs() * zof.abs() * zrv.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the round-13 champion: the "
        "admitted term-structure rangeposvel quad (propagation-speed "
        "slope ratified by oir, ofi_15s and the day-range-position "
        "velocity; +0.1170 at 15s, NW t +28.8) multiplied once more by "
        "|z_300(quoted_spread_ticks)|. Four-layer agreement formed under "
        "UNUSUAL spread states carries extra information: a widened quote "
        "marks stressed, adverse-selection-prone quoting where committed "
        "one-sided agreement is expensive to maintain, an unusually tight "
        "quote marks competitive urgency -- both are non-routine "
        "liquidity backdrops, while constant-spread windows map to "
        "neutral zero and the signal concentrates in rare-spread "
        "episodes. Spread-z was the ONLY live weighting axis through "
        "R13 (rho 0.229 vs parent on the accel quad, retention 1.33); "
        "this ports it from the touchconc lineage to the anchor "
        "lineage. Predicted positive RankIC at 15-300s in the slope "
        "direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14A brief direction (b): spread-z weighting port of "
        "the admitted term-structure rangeposvel quad (round-13 "
        "champion), following the only live weighting pattern "
        "fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad_w_spreadz_abs."
    ),
    compute=compute,
)
