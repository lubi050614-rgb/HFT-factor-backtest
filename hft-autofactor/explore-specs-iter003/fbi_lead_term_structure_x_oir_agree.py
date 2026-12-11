"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_term_structure_x_oir_agree: the watchlist term-structure factor
(30s-lag lead minus 15s-lag lead, the lag-surface slope of the admitted
parent) gated by slow oir-regime agreement -- developing the borderline
900s-only admittee into a gated multi-horizon form.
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
    """(lead30 - lead15) * |zo| gated on regime/slope sign match; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (term.sign() == zo.sign()).cast(pl.Float64)
    return part.select((term * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_agree",
    mechanism=(
        "Gated propagation-speed signal: the admitted watchlist "
        "term-structure factor (30s-lag lead minus 15s-lag lead, both "
        "regime-normalized against the same current touch velocity) "
        "weighted by |z_300(oir)| and emitted only where the slow oir "
        "regime shares the slope's sign. POSITIVE slope means the "
        "reserve lead was stronger further back and is decaying as it "
        "propagates -- the edge is being consumed; NEGATIVE slope means "
        "the lead is strengthening toward the present, still nascent. "
        "The ungated parent survived only at 900s (-0.0052, watchlist); "
        "the regime-agreement gate should concentrate the episodes "
        "where the touch regime is itself aligned with the decay or "
        "build, turning a borderline single-horizon effect into a "
        "multi-horizon one while preserving the parent's negative "
        "direction (decaying-lead rows, when regime-aligned, continue "
        "to mark exhausted propagation)."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: develop the borderline 900s-only "
        "term-structure admittee into a gated multi-horizon form via "
        "oir-regime agreement."
    ),
    compute=compute,
)
