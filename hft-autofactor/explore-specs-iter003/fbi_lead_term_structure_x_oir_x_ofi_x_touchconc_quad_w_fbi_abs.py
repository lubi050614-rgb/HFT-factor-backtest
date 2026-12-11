"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_w_fbi_abs:
conviction-scaled form of the admitted term-structure quad -- the
four-layer agreement further weighted by |z_300(full-book imbalance)|, the
deep-layer tilt magnitude.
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
    """term quad further scaled by |z_300(full-book imbalance)|."""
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
    return part.select((quad * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_w_fbi_abs",
    mechanism=(
        "Deep-layer conviction on the propagation quad: the admitted "
        "term-structure quad (lag-surface slope ratified by oir, ofi_15s "
        "and touch-concentration, weighted by all three) multiplied once "
        "more by |z_300(full-book imbalance)| -- the magnitude of the "
        "reserve layer's own tilt, with no discrete cutoff. The slope "
        "measures propagation speed; the full-book tilt measures how much "
        "committed inventory stands behind the whole queue. A steepening "
        "lead under a strongly skewed deep book is backed by the largest "
        "reserves and should dominate the continuation resolution, while "
        "neutral-deep-book slopes stay in the signal at reduced weight. "
        "Complements the w_oir_abs recipe (regime axis) with the DEEP "
        "axis; the fbi magnitude also enters the lead construction, so "
        "dedup proximity to the parent is the expected failure mode. "
        "Predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (b): conviction-weighting beyond "
        "w_oir_abs -- |fbi| magnitude weight, one weight per base (here "
        "the admitted term-structure quad, R12 t 25.7)."
    ),
    compute=compute,
)
