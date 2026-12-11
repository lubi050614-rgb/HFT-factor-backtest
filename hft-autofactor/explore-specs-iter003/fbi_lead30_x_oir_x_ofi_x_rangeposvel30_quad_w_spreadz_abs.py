"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad_w_spreadz_abs: liquidity-state
conviction port of the admitted double-slow quad -- the quad multiplied once
more by |z_300(quoted_spread_ticks)|, concentrating the signal in unusual
spread states.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
VEL30 = 10   # 10 x 3s rows = 30s range-position diff window
LEAD = 10    # 10 x 3s rows = 30s lead/lag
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
    """lead30 double-slow quad further scaled by |z_300(spread)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv30 = _z(_range_pos().diff(VEL30), W)        # 30s envelope-travel vel
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zrv30.sign())
    ).cast(pl.Float64)
    quad = lead30 * zo.abs() * zof.abs() * zrv30.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the double-slow quad: the "
        "admitted fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad (30s-lag "
        "deep-lead gap ratified by oir, ofi_15s and the 30s "
        "day-range-position velocity; R14 t 23.1, panel rho only 0.27) "
        "multiplied once more by |z_300(quoted_spread_ticks)|. "
        "Slow-slow agreement formed under UNUSUAL spread states carries "
        "extra information: wide quotes mark stressed quoting where "
        "sustained one-sided commitment is expensive, unusually tight "
        "quotes mark competitive urgency -- both non-routine backdrops, "
        "while constant-spread windows map to neutral zero. Spread-z "
        "was the ONLY live weighting axis through R13 and keeps "
        "STRENGTHENING OOS (retention 1.24-1.82 on the R14 premium/"
        "rangepos ports); this is its port to the slowest quad of the "
        "rangepos grid. Predicted positive RankIC at 15-900s in the "
        "lead direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R15D brief direction (e): lead30 x rangeposvel30 "
        "second generation -- spread-z weighting of the admitted "
        "double-slow quad."
    ),
    compute=compute,
)
