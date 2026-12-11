"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_x_oir_x_ofi_x_premiumvel_quad: NEW fourth leg on the quad base --
the touch-concentration display leg is replaced by the premium-velocity leg:
the 15s deep-lead gap gated on oir regime, ofi_15s flow AND
z_300(iopv_velocity) all sharing the lead sign, weighted by all three
magnitudes.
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
    """lead15 * |zo| * |zof| * |zpv| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zpv.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zpv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumvel_quad",
    mechanism=(
        "Creation-side confirmed reserve lead: the admitted champion-triple "
        "base (15s deep-lead gap gated on the oir regime and the "
        "z_300(ofi_15s) flow sharing the gap sign, weighted by both "
        "magnitudes) with a NEW fourth leg -- the regime-normalized premium "
        "velocity z_300(iopv_velocity) must ALSO share the lead sign, with "
        "its magnitude entering the weight. The premium is the gap between "
        "ETF trade price and AP fair value; a displacement drifting WITH a "
        "reserve lead that is itself ratified by quoting regime and "
        "executed aggressor flow is demand-driven ETF flow rather than "
        "stale-anchor drift, and AP creation/redemption accommodates it "
        "only slowly, so the joint episode continues. This swaps the "
        "book-internal touch-concentration leg for the external "
        "arbitrage-side axis, testing whether the fourth-leg payoff comes "
        "from confirmation breadth or from an independent information "
        "source. Predicted positive RankIC at 15-300s in the lead "
        "direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): premium-family fourth legs "
        "replacing touchconc on the fbi_lead x oir x ofi base; the "
        "premium_vel_x_oir_agree lineage (R8 round champion) established "
        "premium velocity as a live axis, here joined as a quad leg."
    ),
    compute=compute,
)
