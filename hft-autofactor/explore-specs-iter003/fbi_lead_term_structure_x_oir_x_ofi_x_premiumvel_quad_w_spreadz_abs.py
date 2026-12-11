"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs:
conviction-weighting port -- the admitted term-structure x premiumvel quad
further weighted by |z_300(quoted_spread_ticks)|: propagation-speed
agreement conditioned on quoting-state rarity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag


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
    """term premiumvel quad further scaled by |z_300(quoted_spread_ticks)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zpv.sign())
    ).cast(pl.Float64)
    quad = term * zo.abs() * zof.abs() * zpv.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the propagation-speed premium "
        "quad: the admitted term-structure x premiumvel quad (lead30 "
        "minus lead15 ratified by oir, ofi_15s and z_300(iopv_velocity), "
        "R13 t 16.4) multiplied once more by "
        "|z_300(quoted_spread_ticks)|. When the reserve edge is "
        "steepening toward the present AND the ETF-vs-NAV gap drifts "
        "the same way, an UNUSUAL spread state marks the propagation as "
        "non-routine: wide quotes flag stressed quoting where building "
        "a confirmed cross-market lead is expensive, tight quotes flag "
        "urgency to front-run the propagation; constant-spread windows "
        "map to neutral zero. Spread-z is the ONLY live conviction "
        "weight (all other quad-base weights died rho >= 0.9995 "
        "clones); this completes the spread-z port grid across the "
        "admitted premium quad bases. Predicted positive RankIC at "
        "15-300s in the slope direction; conflict rows exactly zero; "
        "sparsity under the |mean IC| >= 0.03 floor is the main death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14B brief direction (b): spread-z conviction-weighting "
        "port onto the admitted premium quads -- term-structure x "
        "premiumvel quad x spread-z magnitude weight."
    ),
    compute=compute,
)
