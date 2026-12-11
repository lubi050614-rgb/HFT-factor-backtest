"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_x_oir_div_x_touchconc: triple-confirmation upgrade of the admitted
15s FADE cell with a touch-concentration leg: the unbacked lead is emitted
only where z_300(touch-conc asymmetry) SHARES the lead sign -- executable
display thickness ratifies a reserve move the slow regime still opposes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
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
    """lead15 * |zo| * |zc| on fade rows whose display agrees; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    fade = (lead15.sign() == (-1.0 * zo.sign())).cast(pl.Float64)
    display = (lead15.sign() == zc.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zc.abs() * fade * display).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_div_x_touchconc",
    mechanism=(
        "Display-ratified fade: the admitted 15s fade cell further "
        "restricted to rows where the touch-concentration asymmetry "
        "z_300(bid1/depth5_bid - ask1/depth5_ask) shares the lead's sign. "
        "Here the executable layer VISIBLY supports the unbacked reserve "
        "move -- the best price is thick on the lead side -- yet the slow "
        "quoting regime still leans the opposite way. Displayed size "
        "without regime backing is the cheapest commitment in the book: "
        "it can be pulled in one cancel, which is exactly how such "
        "one-sided displays resolve once their informational bluff is "
        "called. The value carries the lead sign and predicts NEGATIVE "
        "RankIC at 15-60s: the displayed support evaporates and the "
        "implied continuation inverts."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11A brief direction 1: third independent touch-layer "
        "leg on the admitted R10 fade cell fbi_lead_x_oir_div; "
        "touch-concentration chosen (not oir-derived) to stay clear of "
        "the 0.817 watchlist redundancy with fbi_lead_oir_zvel_diff_15s."
    ),
    compute=compute,
)
