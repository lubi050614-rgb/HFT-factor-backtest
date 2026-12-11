"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_term_structure_x_oir_x_ofi_triple_w_oir_abs: conviction-scaled form
of the admitted fbi_lead_term_structure_x_oir_x_ofi_triple -- the
propagation-speed slope further weighted continuously by |z_300(oir)| (the
regime magnitude enters squared), with no discrete cutoff.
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
    """admitted term triple further scaled by |z_300(oir)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign()) & (term.sign() == zof.sign())
    ).cast(pl.Float64)
    triple = term * zo.abs() * zof.abs() * agree
    return part.select((triple * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_triple_w_oir_abs",
    mechanism=(
        "Regime-conviction-scaled propagation speed: the admitted "
        "term-structure triple (lag-surface slope weighted by "
        "|z_300(oir)| x |z_300(ofi_15s)|, gated on both sharing the "
        "slope sign) multiplied once more by |z_300(oir)|, so the "
        "quoting-regime magnitude enters squared with no discrete cutoff. "
        "The slope reads how fast the reserve edge is being consumed or "
        "built as it propagates; under a strongly tilted regime a "
        "slope-flow agreement is backed by committed quoting interest and "
        "should dominate the resolution, while weak-regime agreements "
        "remain in the signal at reduced weight instead of being "
        "excluded. This is the w_oir_abs recipe that beat its parent by "
        "+0.036 IC in round 11 applied to the speed-ratio lead; "
        "predicted positive RankIC at 15-60s, improving on the admitted "
        "triple or dying cleanly in dedup against it."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R12C brief direction 4 extended: magnitude-weighting "
        "the admitted fbi_lead_term_structure_x_oir_x_ofi_triple "
        "(+0.1484 at 15s) by |z_300(oir)| -- the regime conviction axis, "
        "complement to the ofi-weighted sibling."
    ),
    compute=compute,
)
