"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_x_oir_x_ofi_x_premiumlevel_quad: NEW fourth leg on the quad base --
the PREMIUM LEVEL stretch z_300(iopv_premium) as the fourth sign-and-weight
leg: the 15s deep-lead gap gated on oir, ofi_15s and the premium level all
leaning the same way. Backed-extension cell (agree twin of the zext_div
restoration cell).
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


def compute(part: pl.DataFrame) -> pl.Series:
    """lead15 * |zo| * |zof| * |zp| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumlevel_quad",
    mechanism=(
        "Backed extension of a stretched gap: the champion-triple base "
        "(15s deep-lead gap gated on oir regime and ofi_15s flow, weighted "
        "by both magnitudes) with the PREMIUM LEVEL z_300(iopv_premium) as "
        "a fourth sign-and-weight leg. A premium already stretched in the "
        "SAME direction the reserves are leading marks a displacement with "
        "queued commitment behind it: the deep book is not assembling the "
        "restoration trade (that cell belongs to the admitted "
        "fbi_lead_x_premium_zext_div opposite-sign join) but validating "
        "and extending the existing gap, and AP creation must absorb "
        "real one-sided interest before the gap can close. The level leg "
        "is slower than the velocity legs used elsewhere in this family, "
        "so the cell should burn longer. Predicted positive RankIC at "
        "15-900s in the lead direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): premium-family fourth legs; "
        "agree complement of the admitted R10D fbi_lead_x_premium_zext_div "
        "restoration cell, here as a same-sign quad leg without the "
        "extremity selector."
    ),
    compute=compute,
)
