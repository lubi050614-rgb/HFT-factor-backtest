"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_term_structure_15s: the TERM STRUCTURE of the cross-level lead --
the 30s-lag lead factor minus the 15s-lag lead factor, both
regime-normalized. Is the deep book's lead ACCELERATING (strengthening as
it approaches the present) or decaying?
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
    """lead30 - lead15 (both z-scored leads); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                          # touch z-velocity now
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)    # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)    # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    return part.select((lead30 - lead15).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_15s",
    mechanism=(
        "Term structure of the reserve lead: the 30s-lag lead factor "
        "minus the 15s-lag lead factor, each regime-normalized, both "
        "measured against the SAME current touch z-velocity. This is a "
        "propagation-speed signal no single-lag factor can provide: it "
        "asks whether the deep book's informational edge is gathering "
        "steam or burning out as it travels toward the touch. If the "
        "15s lead dominates (term NEGATIVE), the reserve signal is "
        "strengthening toward the present -- information still arriving, "
        "the touch yet to fully react, continuation ahead. If the 30s "
        "lead dominates (term POSITIVE), the reserve signal was stronger "
        "further back and is decaying as it propagates -- the lead is "
        "already being consumed by the touch, so the remaining edge is "
        "smaller and fade risk rises. The slope across lags thus "
        "discriminates mature from nascent reserve moves at a fixed "
        "point in time."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 3 (term structure of "
        "leads -- propagation speed of information across layers)."
    ),
    compute=compute,
)
