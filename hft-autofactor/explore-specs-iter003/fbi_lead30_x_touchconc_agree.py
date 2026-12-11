"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead30_x_touchconc_agree: the 30s-lag deep-lead confirmed by the touch
layer -- emitted weighted by |z_300(touch-conc)| only when the
touch-concentration z shares the 30s-lag lead sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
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
    """lead30 * |zc| gated on touch-conc sharing the gap sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (lead30.sign() == zc.sign()).cast(pl.Float64)
    return part.select((lead30 * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_touchconc_agree",
    mechanism=(
        "Touch-layer confirmation of the deeper-lag lead: the 30s-lag "
        "deep-lead gap (admitted fbi_lead30 parent, -0.1465) weighted "
        "by |z_300(touch-concentration asymmetry)|, emitted only where "
        "the touch-concentration z shares the lead sign. A 30s reserve "
        "lead is a slower program whose validation must come from "
        "somewhere; the touch layer -- how much of top-5 depth sits at "
        "the very best price -- is the natural independent ratifier, "
        "since it reflects executable intent rather than deep imbalance "
        "history. When reserves led bid half a minute ago and the best "
        "bid is now thick relative to its stack, propagation has "
        "reached the tradeable tip and continuation in the value's sign "
        "direction is predicted positive at 15-300s. Rows with neutral "
        "or opposite touch concentration zero out, keeping only the "
        "ratified subset."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R10B family brief: 30s-lag lead confirmed by the "
        "touch layer (independent confirmatory leg)."
    ),
    compute=compute,
)
