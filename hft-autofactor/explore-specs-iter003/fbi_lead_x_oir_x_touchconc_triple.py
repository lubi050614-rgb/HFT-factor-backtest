"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_x_oir_x_touchconc_triple: leg-swap of the admitted champion
fbi_lead_x_oir_x_ofi_triple (+0.1184, highest OOS t in the project) --
the touch-concentration z REPLACES ofi_15s as the fast confirmatory leg.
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
    """lead15 * |zo| * |zc| gated on regime AND display sharing gap sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign()) & (lead15.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select((lead15 * zo.abs() * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_touchconc_triple",
    mechanism=(
        "Display-leg swap of the champion triple: the admitted "
        "fbi_lead_x_oir_x_ofi_triple (15s lead weighted by |z_300(oir)| "
        "x |z_300(ofi_15s)|, both sharing the gap sign) with the fast "
        "leg SWAPPED from executed order flow to the touch-concentration "
        "z. The question is whether the lead cell's fast confirmation "
        "comes from the display layer as well as from aggressor flow: "
        "reserves leading, the quoting regime aligned, and the best "
        "price thickening on the same side constitute front-end "
        "commitment of a different economic origin (visible inventory "
        "allocation rather than executed urgency). Predicted positive "
        "RankIC at 15-60s like the parent; if the display leg "
        "concentrates as well, the two triples bracket independent "
        "confirmation channels."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11A brief direction 6: leg-swap variant of the "
        "admitted fbi_lead_x_oir_x_ofi_triple (+0.1184, highest OOS t in "
        "the project, treated as gate-only parent)."
    ),
    compute=compute,
)
