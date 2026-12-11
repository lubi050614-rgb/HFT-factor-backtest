"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead30_x_oir_div_x_touchconc: triple-confirmation upgrade of the
admitted 30s-lag FADE cell with a touch-concentration leg: the stale
unbacked lead is emitted only where z_300(touch-conc asymmetry) SHARES the
lead sign -- a 30s-old contradicted move whose only visible support is
top-of-book thickness.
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
    """lead30 * |zo| * |zc| on fade rows whose display agrees; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                       # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    fade = (lead30.sign() == (-1.0 * zo.sign())).cast(pl.Float64)
    display = (lead30.sign() == zc.sign()).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zc.abs() * fade * display).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_div_x_touchconc",
    mechanism=(
        "Stale-display fade: the admitted 30s-lag fade cell further "
        "restricted to rows where the touch-concentration asymmetry "
        "z_300(bid1/depth5_bid - ask1/depth5_ask) shares the lead's "
        "sign. A reserve move from 30s ago that the slow regime still "
        "opposes, and whose ONLY remaining visible support is thickness "
        "at the best price, is the textbook profile of passive "
        "absorption or abandoned intent: the initiating program never "
        "recruited the quoting regime, so what persists at the touch is "
        "inventory that must eventually be unwound, not conviction that "
        "propagates. The value carries the lead sign and predicts "
        "NEGATIVE RankIC over 15-300s: the lingering display is cleared "
        "against the lead's direction."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11A brief direction 1: touch-layer third leg on the "
        "admitted R10 30s-lag fade cell fbi_lead30_x_oir_div (-0.1540 at "
        "30s); confirmatory leg kept independent of the oir-derived "
        "redundancy cluster."
    ),
    compute=compute,
)
