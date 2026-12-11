"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_term_structure_x_oir_x_ofi_x_premiumlevel_quad: MISSING pairing --
the propagation-speed slope gated on oir, ofi_15s AND z_300(iopv_premium)
all sharing the slope sign, weighted by all three magnitudes.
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
    """term * |zo| * |zof| * |zp| gated on all three sharing slope sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zp.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * zp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_premiumlevel_quad",
    mechanism=(
        "Stretched gap confirms propagation speed: the admitted "
        "term-structure quad base (lead30 minus lead15, the lag-surface "
        "slope of the reserve lead, gated on oir and ofi_15s sharing "
        "the slope sign) with the premium LEVEL z_300(iopv_premium) as "
        "the fourth sign-and-weight leg. The slope measures how fast "
        "the reserve edge is building toward the present; a gap already "
        "STRETCHED in the slope direction means the propagation has "
        "accumulated real one-sided commitment, so AP creation must "
        "absorb it before the slope can reverse -- a level-confirmed "
        "counterpart of the admitted premium-velocity leg (which tests "
        "drift instead of stretch). The level leg is slower, so this "
        "cell should burn longer and reach further into the horizon "
        "structure than its velocity twin. This is the MISSING cell: "
        "term x premiumvel was admitted, term x premiumlevel never "
        "tried. Predicted positive RankIC at 15-300s in the slope "
        "direction; conflict rows exactly zero; dedup vs the "
        "premiumvelocity twin is the main death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R14B brief direction (d): missing premium pairings -- "
        "term-structure base with the premium LEVEL leg (admitted "
        "sibling fbi_lead_term_structure_x_premiumvel quad supplies the "
        "velocity-leg twin)."
    ),
    compute=compute,
)
