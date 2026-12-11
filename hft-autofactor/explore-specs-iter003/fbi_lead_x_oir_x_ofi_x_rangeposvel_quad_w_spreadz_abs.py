"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs: conviction-weighting
port of the admitted single-lag rangeposvel quad -- the quad multiplied once
more by |z_300(quoted_spread_ticks)|, concentrating the signal in unusual
liquidity states.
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
    """lead15 quad further scaled by |z_300(quoted_spread_ticks)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)           # envelope-travel velocity
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrv.sign())
    ).cast(pl.Float64)
    quad = lead15 * zo.abs() * zof.abs() * zrv.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the single-lag anchor quad: the "
        "admitted fbi_lead_x_oir_x_ofi_x_rangeposvel_quad (15s deep-lead "
        "gap ratified by oir, ofi_15s and the day-range-position "
        "velocity; R13, NW t +24.2) multiplied once more by "
        "|z_300(quoted_spread_ticks)|. Envelope-confirmed reserve "
        "agreement formed under UNUSUAL spread states carries extra "
        "information: wide quotes mark stressed quoting where one-sided "
        "commitment is expensive to maintain, unusually tight quotes "
        "mark competitive urgency -- both non-routine backdrops, while "
        "constant-spread windows map to neutral zero and the signal "
        "concentrates in rare-spread episodes. Spread-z was the ONLY "
        "live weighting axis through R13; this is its port to the "
        "single-lag anchor quad, giving a second base for the pattern. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14A brief direction (b): spread-z weighting port of "
        "the admitted single-lag rangeposvel quad -- second base of the "
        "only live weighting pattern."
    ),
    compute=compute,
)
