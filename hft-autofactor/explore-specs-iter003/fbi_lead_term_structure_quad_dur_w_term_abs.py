"""Explore-lane prototype spec (iter-003 round 14, family R14D).

fbi_lead_term_structure_quad_dur_w_term_abs: NEGATIVE-SIGN chain port --
duration analog of the admitted term-structure quad: trailing-300s share of
rows where the propagation-speed slope (lead30 minus lead15) sign is shared
by oir, ofi_15s and touchconc, signed by the slope and weighted by |slope|.
Sibling on the champion base realized a NEGATIVE RankIC; expected negative.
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
    """sign(term) x |term| x trailing share of quad-agree rows."""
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
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * term.sign() * term.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_quad_dur_w_term_abs",
    mechanism=(
        "Sustained slope-confirmed propagation, duration-purified: the "
        "trailing-300s SHARE of rows where the term-structure slope "
        "(lead30 minus lead15 of the deep-reserve lead, the admitted "
        "quad base) sign is shared simultaneously by the oir regime, the "
        "ofi_15s flow and the touch-concentration display, signed by the "
        "slope and weighted by |slope|. The champion-base sibling of "
        "this construction (fbi_lead_quad_dur_w_lead_abs) realized a "
        "significant NEGATIVE RankIC (-0.1208 at 15s, 4 horizons) and "
        "replaced the negative fbi_lead_ts_agree: duration weighting "
        "purifies the LATE-STAGE episodes of the R6 lineage, while the "
        "pulse quads isolate the early-stage ones. Minutes of unbroken "
        "four-layer slope coherence mark a propagation program that is "
        "crowded and mostly executed -- the executable edge has already "
        "been consumed, and continuation exhausts into reversion against "
        "the slope. Predicted NEGATIVE RankIC at 15-300s; warm-up null, "
        "never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R14D brief direction (c): fbi_lead duration "
        "negative-sign chain -- port the admitted lead-abs-weighted quad "
        "duration (fbi_lead_quad_dur_w_lead_abs) to the term-structure "
        "quad base."
    ),
    compute=compute,
)
