"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_x_oir_x_ofi_x_wdi_quad: cross-leg variant of the champion quad --
the touch-concentration display leg is REPLACED by wdi, the whole-book
depth-weighted imbalance, testing whether the fourth confirmation survives
a different measurement of the book side.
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
    """lead15 * |zo| * |zof| * |zw| gated on all three sharing gap sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zw.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zw.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_wdi_quad",
    mechanism=(
        "Whole-book-confirmed reserve lead: the champion quad's "
        "touch-concentration leg replaced by z_300(wdi), the "
        "depth-weighted whole-book imbalance -- the 15s deep-lead gap is "
        "emitted only when the oir regime, z_300(ofi_15s) flow AND the "
        "wdi book tilt all share the lead sign, weighted by all three "
        "magnitudes. wdi is a distinct measurement of the book side: "
        "where touch-concentration reads best-price thickness piling in, "
        "wdi reads the depth-weighted tilt of the top-5 book as a whole, "
        "correlated with oir but not identical to it. If the four-layer "
        "agreement survives the leg swap, the confirmation effect is "
        "about book-side coherence generally rather than touch display "
        "specifically; predicted positive RankIC at 15-60s like the "
        "champion, or informative dedup death if wdi is too collinear "
        "with oir to add a leg."
    ),
    info_set="oir, ofi_15s, wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R12C brief direction 6: cross-leg quad replacing the "
        "touchconc display leg of the admitted champion quad with wdi; "
        "round-12 policy of varied MEASUREMENTS rather than more "
        "same-lineage stacking."
    ),
    compute=compute,
)
