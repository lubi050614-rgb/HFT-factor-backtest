"""Explore-lane prototype spec (iter-003 round 14, family R14D).

fbi_lead30_quad_dur_w_lead_abs: NEGATIVE-SIGN chain port -- duration analog
of the admitted 30s-lag quad: trailing-300s share of rows where the 30s
deep-lead gap sign is shared by oir, ofi_15s and touchconc, signed by the
lead and weighted by |lead|. Negative RankIC expected like the
champion-base sibling; slow lag should sharpen the late-stage reading.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s lead/lag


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
    """sign(lead30) x |lead30| x trailing share of quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zc.sign())
        & (lead30.sign() == zof.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead30.sign() * lead30.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_quad_dur_w_lead_abs",
    mechanism=(
        "Sustained slow-lag lead coherence, duration-purified: the "
        "trailing-300s SHARE of rows where the 30s deep-lead gap sign "
        "(deep z-velocity 30s ago minus touch z-velocity, z-scored -- "
        "the admitted lead30 quad base) is shared simultaneously by the "
        "oir regime, the touch-concentration display and the ofi_15s "
        "flow, signed by the lead and weighted by |lead30|. The "
        "champion-base sibling of this construction "
        "(fbi_lead_quad_dur_w_lead_abs) realized a significant NEGATIVE "
        "RankIC (-0.1208 at 15s): duration weighting purifies the "
        "LATE-STAGE episodes of the purified R6 ts_agree lineage. The "
        "half-minute lag should sharpen the effect -- a program that is "
        "still quad-confirmed 30s after inception AND has held that "
        "confirmation for minutes is the most executed, most crowded "
        "cell of the propagation chain, and continuation exhausts into "
        "reversion against the lead sign. Predicted NEGATIVE RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R14D brief direction (c): fbi_lead duration "
        "negative-sign chain -- port the admitted lead-abs-weighted quad "
        "duration (fbi_lead_quad_dur_w_lead_abs) to the fbi_lead30 quad "
        "base."
    ),
    compute=compute,
)
