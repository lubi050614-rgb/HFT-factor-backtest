"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs: conviction-weighting
port -- the admitted premiumvel quad further weighted by
|z_300(quoted_spread_ticks)|, concentrating the arbitrage-side confirmed
lead signal in unusual liquidity states.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """premiumvel quad further scaled by |z_300(quoted_spread_ticks)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zpv.sign())
    ).cast(pl.Float64)
    quad = lead15 * zo.abs() * zof.abs() * zpv.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the premiumvel quad: the admitted "
        "four-layer premium-velocity agreement (lead15 ratified by oir, "
        "ofi_15s and z_300(iopv_velocity), R13 t 21.1) multiplied once "
        "more by |z_300(quoted_spread_ticks)|. Four-layer "
        "arbitrage-side-confirmed leads formed under UNUSUAL spread "
        "states carry extra information: a widened quote marks stressed, "
        "adverse-selection-prone quoting where keeping reserves, regime, "
        "aggressor flow and the ETF-vs-NAV drift all aligned is "
        "expensive to maintain, while an unusually tight quote marks "
        "competitive urgency -- both are non-routine liquidity backdrops "
        "for the AP-accommodated displacement, and constant-spread "
        "windows map to neutral zero, concentrating the signal in "
        "rare-spread episodes. Spread-z is the ONLY live conviction "
        "weight (every other quad-base weight died rho >= 0.9995 "
        "clones); this is the exact port that won in R13 on the accel "
        "quad (rho 0.229 vs parent, retention 1.33), applied to the "
        "premiumvel base. Predicted positive RankIC at 15-300s in the "
        "lead direction; conflict rows exactly zero; sparsity under the "
        "|mean IC| >= 0.03 floor is the main death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14B brief direction (b): spread-z conviction-weighting "
        "port onto the admitted premium quads -- the R13 accel-quad "
        "w_spreadz_abs winner recipe applied to the premiumvel base."
    ),
    compute=compute,
)
