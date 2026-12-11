"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_touchconc_quad: alternative
composition -- a KINEMATIC HYBRID base (term-structure slope plus building
acceleration, both z-scale) replaces the single-lag lead, gated on oir,
ofi_15s and touchconc sharing the hybrid sign, weighted by all three.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / accel differencing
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
    """(term + accel) * |zo| * |zof| * |zc| gated on shared hybrid sign."""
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
    acc = _z(lead15.diff(VEL), W)                   # building acceleration
    hybrid = term + acc                             # two kinematic readings
    agree = (
        (hybrid.sign() == zo.sign())
        & (hybrid.sign() == zof.sign())
        & (hybrid.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select(
        (hybrid * zo.abs() * zof.abs() * zc.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_touchconc_quad",
    mechanism=(
        "Kinematic hybrid base quad: the admitted term-structure slope "
        "(lead30 minus lead15: is the reserve edge gathering steam or "
        "burning out as it propagates?) SUMMED with the admitted building "
        "acceleration (15s acceleration of the lead: is the edge "
        "compounding right now?) into a single base, gated on oir, "
        "ofi_15s and touch-concentration sharing the hybrid sign, "
        "weighted by all three magnitudes. The two kinematic readings are "
        "different derivatives of the lag surface -- slope across lags "
        "versus curvature across time -- so their sum double-counts "
        "programs that are BOTH steepening toward the present and "
        "accelerating now, while mixed readings partially cancel toward "
        "zero. Both parents were R12 admissions (t 25.7 / t 42.0); the "
        "hybrid tests whether their intersection is stronger than either "
        "margin, or dedup-dead against both. Predicted positive RankIC "
        "at 15-60s in the hybrid direction."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (c): term_structure x accel "
        "hybrid base with the touchconc fourth leg; both parent bases "
        "admitted as quads in R12."
    ),
    compute=compute,
)
