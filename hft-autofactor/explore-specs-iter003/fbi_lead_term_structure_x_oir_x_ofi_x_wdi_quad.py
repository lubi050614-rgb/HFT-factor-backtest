"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_term_structure_x_oir_x_ofi_x_wdi_quad: cross-leg variant of the
term-structure quad -- the touch-concentration display leg is REPLACED by
wdi, testing the speed-ratio lead under whole-book-imbalance confirmation.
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
    """term * |zo| * |zof| * |zw| gated on all three sharing slope sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zw.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * zw.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_wdi_quad",
    mechanism=(
        "Whole-book-confirmed propagation speed: the admitted "
        "term-structure triple (lag-surface slope gated on oir and "
        "ofi_15s sharing the slope sign) with its fourth leg as "
        "z_300(wdi) -- the depth-weighted whole-book tilt must also "
        "share the slope sign, with its magnitude entering the weight. "
        "The slope says whether the reserve edge is building or decaying "
        "as it propagates; when the top-5 book's depth-weighted tilt "
        "leans the same way, the mid-book queue geometry corroborates "
        "the propagation reading rather than the slope being an artifact "
        "of far-depth reshuffling. wdi is correlated with oir but "
        "measures queue-depth weighting rather than top-of-book ratio, "
        "so the leg swap tests whether book-side coherence generally "
        "confirms the speed ratio; predicted positive RankIC at 15-60s."
    ),
    info_set="oir, ofi_15s, wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R12C brief direction 6 extended: wdi display leg on "
        "the admitted fbi_lead_term_structure_x_oir_x_ofi_triple "
        "(+0.1484 at 15s); varied measurement, same confirmation role."
    ),
    compute=compute,
)
