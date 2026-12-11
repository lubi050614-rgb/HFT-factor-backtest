"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_term_premiumvel_quad_dur_w_term_abs: duration analog of the admitted
term-structure x premiumvel quad -- trailing share of rows where the
propagation-speed slope is ratified by oir, ofi_15s and premium velocity,
signed by the slope and weighted by |term|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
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
    """sign(term) x |term| x trailing share of term-premiumvel agree rows."""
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
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * term.sign() * term.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_premiumvel_quad_dur_w_term_abs",
    mechanism=(
        "Sustained arbitrage-confirmed propagation speed: the duration "
        "analog of the admitted fbi_lead_term_structure x oir x ofi x "
        "premiumvel quad (R13, t 16.4) -- trailing-300s SHARE of rows "
        "where the lag-surface slope (lead30 minus lead15) is "
        "simultaneously shared by the oir regime, the ofi_15s flow and "
        "z_300(iopv_velocity), signed by the slope and weighted by "
        "|term|. The pulse form fires when the reserve edge is briefly "
        "building faster at the long lag while the premium drifts the "
        "same way; this asks whether MINUTES of unbroken slope-plus-"
        "premium coherence -- a propagation regime with a persistent "
        "cross-market expression that AP baskets absorb only slowly -- "
        "carries continuation conviction that scales with the slope "
        "magnitude. Duration substrate on a freshly-admitted gate is the "
        "project's most reliable upgrade path. Predicted positive RankIC "
        "at 15-300s in the slope direction; warm-up null, never "
        "zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14B brief direction (a): duration forms of the "
        "premium quad bases -- trailing share of the full quad agreement "
        "on the admitted term-structure x premiumvel quad."
    ),
    compute=compute,
)
