"""Explore-lane prototype spec (iter-003 R13, family R13D).

fbi_lead_quad_dur_w_lead_abs: duration analog of the fbi_lead quad
confirmation stack -- trailing share of rows where the deep-reserve lead
sign is shared by oir, ofi_15s AND touch-conc simultaneously, weighted by
the lead magnitude (sustained coherent lead regime, not single pulses).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """sign(lead) x |lead| x trailing share of quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zc.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_quad_dur_w_lead_abs",
    mechanism=(
        "Sustained quad-confirmed reserve lead: the duration analog of "
        "the admitted fbi_lead quad pulse stack -- trailing-300s SHARE "
        "of rows where the deep-reserve lead15 sign (full-book "
        "z-velocity 15s ago minus touch z-velocity, z-scored) is shared "
        "simultaneously by the oir regime, the ofi_15s flow and the "
        "touch-concentration display, signed by the lead and weighted by "
        "|lead15|. The pulse cells (R11/R12 quad family, t up to 42) "
        "fire on isolated coherent rows; this asks whether MINUTES of "
        "unbroken four-layer coherence -- deep reserves persistently "
        "ahead while quoting intent, aggressor flow and executable "
        "display all keep confirming -- is a structural propagation "
        "regime whose continuation conviction scales with the lead "
        "magnitude. New duration substrate: no dur form of the quad "
        "gate exists. Predicted positive RankIC at 15-300s like the "
        "pulse family; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13D brief directions (a)+(b): fbi_lead quad "
        "gate-state duration weighted by lead magnitude -- porting "
        "conviction-weighting to a gate with no duration form yet."
    ),
    compute=compute,
)
