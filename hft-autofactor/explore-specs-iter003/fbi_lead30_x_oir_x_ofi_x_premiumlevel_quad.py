"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead30_x_oir_x_ofi_x_premiumlevel_quad: MISSING pairing -- the 30s-lag
deep-lead gap gated on oir, ofi_15s AND z_300(iopv_premium) all sharing the
lead sign, weighted by all three magnitudes. Slow lead x slow level axis.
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
    """lead30 * |zo| * |zof| * |zp| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                     # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zp.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * zp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_premiumlevel_quad",
    mechanism=(
        "Slow program meets the slowest premium axis: the 30s-lag "
        "deep-lead gap (full-book z-velocity from half a minute ago "
        "minus touch z-velocity now) gated on the oir regime, the "
        "z_300(ofi_15s) flow AND the premium LEVEL z_300(iopv_premium) "
        "all sharing the lead sign, weighted by all three magnitudes. "
        "The fbi_lead30 lineage pairs best with slow-integrating "
        "confirmation axes (w_oir_abs upgraded it to t 32.1; the "
        "premium-velocity leg was admitted at t 16.7 in R13); the "
        "premium LEVEL is the slowest axis of all, since a stretched "
        "ETF-vs-NAV gap reflects minutes of accumulated one-sided "
        "interest. A half-minute-old reserve program whose direction is "
        "matched by an ALREADY-STRETCHED gap is fundamental placement "
        "with queued AP commitment behind it, not touch churn, and "
        "should propagate to the longest horizons. This is the MISSING "
        "cell: lead30 x premiumvel was admitted, lead30 x premiumlevel "
        "never tried. Predicted positive RankIC at 15-900s in the lead "
        "direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R14B brief direction (d): missing premium pairings -- "
        "lead30 base with the premium LEVEL leg (the admitted sibling "
        "fbi_lead30_x_premiumvel quad supplies the velocity-leg twin)."
    ),
    compute=compute,
)
