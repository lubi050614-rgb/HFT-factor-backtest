"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_x_oir_extreme1p5:
regime-concentrated form of the term-structure quad -- the four-layer
agreement on the propagation-speed slope emitted ONLY when the quoting
regime is extreme (|z_300(oir)| >= 1.5), else exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag
EXT = 1.5    # regime extremity threshold (in z units)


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


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """term quad, exact-0.0 unless |z_300(oir)| >= 1.5."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zc.sign())
    ).cast(pl.Float64)
    quad = term * zo.abs() * zof.abs() * zc.abs() * agree
    ext = (zo.abs() >= EXT).cast(pl.Float64)
    return part.select((quad * ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_x_oir_extreme1p5",
    mechanism=(
        "Regime-concentrated propagation speed: the term-structure quad "
        "(lag-surface slope gated on oir, ofi_15s and touch-conc all "
        "sharing the slope sign, weighted by all three magnitudes) "
        "emitted ONLY when the quoting regime is itself extreme, "
        "|z_300(oir)| >= 1.5, else exactly zero. The slope reads how "
        "fast the reserve edge is building or decaying as it propagates; "
        "under a strongly tilted regime a slope confirmed on every "
        "front-end layer is a committed propagation -- the market is "
        "stretched AND every layer is paying to move the same way, so "
        "continuation of the build or consumption is the likely "
        "resolution. Under moderate regimes the same four-way agreement "
        "is partly queue churn and is zeroed. Round-6 pattern: 1.5-sigma "
        "gates live on slow layers, 3-sigma dies; predicted positive "
        "RankIC at 15-300s."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12C brief direction 5 extended: 1.5-sigma extremity "
        "gate on the term-structure quad (direction 1); the round-6 "
        "lesson that 1.5-sigma gates live on slow layers while 3-sigma "
        "dies."
    ),
    compute=compute,
)
