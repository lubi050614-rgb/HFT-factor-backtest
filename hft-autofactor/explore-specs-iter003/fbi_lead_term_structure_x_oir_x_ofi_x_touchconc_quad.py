"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad: quad-confirmation
upgrade of the admitted fbi_lead_term_structure_x_oir_x_ofi_triple (+0.1484
at 15s) -- the propagation-speed slope additionally requires the
touch-concentration display to share its sign, weighted by all three
confirmation magnitudes.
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
    """term * |zo| * |zof| * |zc| gated on all three sharing slope sign."""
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
    return part.select(
        (term * zo.abs() * zof.abs() * zc.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad",
    mechanism=(
        "Display-confirmed propagation speed: the admitted term-structure "
        "triple (lead30 minus lead15, the lag-surface slope of the reserve "
        "lead, weighted by |z_300(oir)| x |z_300(ofi_15s)| and gated on "
        "both sharing the slope sign) gains a fourth leg -- the "
        "touch-concentration display must ALSO share the slope sign, with "
        "its magnitude entering the weight. The slope measures how fast "
        "the reserve edge is being consumed or built as it propagates "
        "toward the present; when quoting regime, executed aggressor flow "
        "AND best-price thickness all lean the same way, the propagation "
        "chain deep -> touch is corroborated on every observable layer at "
        "once. Coverage drops relative to the triple, so the bet is that "
        "per-row conviction rises more than coverage falls; predicted "
        "positive RankIC at 15-60s like the parent, else dies cleanly in "
        "dedup as its strict superset."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12C brief direction 1: touchconc fourth leg on the "
        "admitted fbi_lead_term_structure_x_oir_x_ofi_triple (+0.1484 at "
        "15s); round-12 policy of extending multi-confirmation only via "
        "varied lead measurements, the speed-ratio lead here."
    ),
    compute=compute,
)
