"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_extreme1p5_x_oir_agree: the 15s deep-lead emitted only in the
1.5sigma extreme regime AND with the slow oir regime agreeing -- extreme
regime plus flow confirmation, weighted by |z_300(oir)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD = 5     # 5 x 3s rows = 15s lead/lag
THRESH = 1.5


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
    """lead15 * |zo| gated on |lead15| >= 1.5 AND regime sign match; else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    extreme = (lead15.abs() >= THRESH).cast(pl.Float64)
    agree = (lead15.sign() == zo.sign()).cast(pl.Float64)
    return part.select((lead15 * zo.abs() * extreme * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_extreme1p5_x_oir_agree",
    mechanism=(
        "Extreme-regime reserve leads with flow confirmation: the 15s "
        "deep-lead emitted only where its magnitude exceeds 1.5sigma AND "
        "the slow touch regime z_300(oir) shares its sign, weighted by "
        "|z_300(oir)|; all other rows exactly zero. This upgrades the "
        "admitted fbi_lead_extreme_1p5sig_15s (-0.0872) with the "
        "regime-agreement leg: the extreme gate already isolates "
        "deliberate, unmistakable reserve moves, and the oir-agreement "
        "condition then keeps only those the executable layer backs "
        "over the slow window. An extreme lead with the sustained "
        "top-of-book stacked behind it is a fully committed program "
        "rather than a transient depth flicker; the double-conditioned "
        "cell is predicted positive (continuation in the value's sign "
        "direction), the extreme-regime analogue of the admitted "
        "oir-agree flip."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: extreme-regime + flow confirmation "
        "on the lead gate (1.5sigma threshold from rounds 6-7, oir "
        "agreement leg from the admitted agree cell)."
    ),
    compute=compute,
)
