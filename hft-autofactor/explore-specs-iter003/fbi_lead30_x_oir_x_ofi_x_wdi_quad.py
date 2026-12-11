"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead30_x_oir_x_ofi_x_wdi_quad: cross-leg variant on the deeper lag --
the 30s deep-lead gap confirmed by oir, ofi_15s AND wdi (whole-book tilt
replaces the touch display leg), weighted by all three magnitudes.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """lead30 * |zo| * |zof| * |zw| gated on all three sharing gap sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zw.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * zw.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_wdi_quad",
    mechanism=(
        "Whole-book-confirmed slow propagation: the 30s deep-lead gap "
        "emitted only when the oir regime, z_300(ofi_15s) flow AND "
        "z_300(wdi) whole-book tilt all share the lead sign, weighted by "
        "all three magnitudes. The admitted 30s-lag lineage is confirmed "
        "through the touch display; here the display leg is swapped for "
        "the depth-weighted book tilt, asking whether a half-minute-old "
        "reserve program survives confirmation through QUEUE geometry "
        "instead of best-price thickness: a slow program whose mid-book "
        "depth weighting leans with it has room to keep propagating, "
        "while one against the queue tilt is likelier to stall. This "
        "cell also stands in for the missing oir leg of the admitted "
        "triple; predicted positive RankIC at 15-300s in the lead "
        "direction."
    ),
    info_set="oir, ofi_15s, wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R12C brief direction 6 extended: wdi display leg on "
        "the 30s-lag lead, combining direction 3's lead measurement with "
        "direction 6's leg swap."
    ),
    compute=compute,
)
