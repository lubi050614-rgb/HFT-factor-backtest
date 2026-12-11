"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad_w_spreadz_abs:
liquidity-state conviction port of the admitted hybrid anchor-plus-arbitrage
quad -- the quad multiplied once more by |z_300(quoted_spread_ticks)|,
shifting the watchlist-wall parent's coverage via the only live weighting
axis.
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
    """hybrid quad further scaled by |z_300(quoted_spread_ticks)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    leg = zrv + zpv                                # anchor + arbitrage hybrid
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == leg.sign())
    ).cast(pl.Float64)
    quad = lead15 * zo.abs() * zof.abs() * leg.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the hybrid quad: the admitted "
        "fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad (15s "
        "deep-lead gap ratified by oir, ofi_15s and the SUM of "
        "day-range-position velocity z plus premium velocity z; R14 t "
        "22.0) multiplied once more by |z_300(quoted_spread_ticks)|. "
        "The parent sits at the watchlist wall (rho 0.848 vs the "
        "fbi_lead_x_oir_x_ofi_triple base); dimension-change is "
        "mandatory, and spread-z is the only live weighting axis -- it "
        "moved every R14 port to panel rho 0.12-0.20 against its "
        "parent with retention 1.24-1.82 (OOS STRONGER than IS). "
        "Double-confirmed displacement formed under unusual spread "
        "states (wide = stressed quoting, tight = competitive urgency) "
        "marks non-routine backdrops; constant-spread windows map to "
        "neutral zero. Predicted positive RankIC at 15-300s in the "
        "lead direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, "
        "iopv_velocity, quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R15D brief free slot: the strongest variant seen -- "
        "spread-z weighting of the watchlist-wall hybrid quad "
        "(mandatory dimension-change on the only live weighting axis)."
    ),
    compute=compute,
)
