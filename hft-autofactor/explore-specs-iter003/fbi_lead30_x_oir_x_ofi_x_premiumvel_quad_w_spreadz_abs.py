"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead30_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs: conviction-weighting
port -- the admitted 30s-lag premiumvel quad further weighted by
|z_300(quoted_spread_ticks)|: slow-lag arbitrage-side agreement conditioned
on quoting-state rarity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s lead/lag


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
    """lead30 premiumvel quad further scaled by |z_300(quoted_spread_ticks)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                     # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zpv.sign())
    ).cast(pl.Float64)
    quad = lead30 * zo.abs() * zof.abs() * zpv.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the slow-lag premium quad: the "
        "admitted 30s-lag four-layer premium-velocity agreement (lead30 "
        "ratified by oir, ofi_15s and z_300(iopv_velocity), R13 t 16.7) "
        "multiplied once more by |z_300(quoted_spread_ticks)|. The "
        "fbi_lead30 lineage showed the slow lag responds best to "
        "conviction weighting (the w_oir_abs regime weight upgraded it "
        "to t 32.1 in R12); here the slow arbitrage-axis quad is "
        "conditioned on the quoting-state rarity instead. A half-minute-"
        "old program whose ETF-vs-NAV drift is still confirmed under an "
        "UNUSUAL spread state (wide = stressed quoting, tight = "
        "competitive urgency) is a non-routine persistent placement, "
        "while constant-spread windows map to neutral zero. Spread-z is "
        "the ONLY live conviction weight (all other quad-base weights "
        "died rho >= 0.9995 clones). Predicted positive RankIC at "
        "15-900s in the lead direction; conflict rows exactly zero; "
        "sparsity under the |mean IC| >= 0.03 floor is the main death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14B brief direction (b): spread-z conviction-weighting "
        "port onto the admitted premium quads -- slow-lag lead30 x "
        "premiumvel quad x spread-z magnitude weight."
    ),
    compute=compute,
)
