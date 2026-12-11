"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_term_structure_x_oir_x_ofi_triple: triple-confirmation upgrade of
the admitted fbi_lead_term_structure_x_oir_agree (+0.1559 at 15s, 3
horizons) -- the propagation-speed slope now requires z_300(ofi_15s) to
share its sign as an independent fast-flow third leg.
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
    """term * |zo| * |zof| gated on regime AND flow sharing slope sign."""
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
    return part.select((term * zo.abs() * zof.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_triple",
    mechanism=(
        "Flow-confirmed propagation speed: the admitted term-structure "
        "cell (lead30 minus lead15, the lag-surface slope of the reserve "
        "lead, weighted by |z_300(oir)| and gated on the oir regime "
        "sharing the slope sign) gains an independent third leg -- the "
        "slope is emitted only where z_300(ofi_15s) ALSO shares its "
        "sign. The slope measures how fast the reserve edge is being "
        "consumed or built as it propagates toward the present; when "
        "executed aggressor flow is simultaneously leaning the same way, "
        "the decay or build is corroborated by real urgency rather than "
        "queue reshuffling alone. The cell keeps the admitted parent's "
        "direction -- predicted positive RankIC at 15-60s, with the "
        "third leg concentrating the regime-aligned subset."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 3: ofi_15s third leg on the "
        "admitted fbi_lead_term_structure_x_oir_agree (+0.1559 at 15s, 3 "
        "horizons)."
    ),
    compute=compute,
)
