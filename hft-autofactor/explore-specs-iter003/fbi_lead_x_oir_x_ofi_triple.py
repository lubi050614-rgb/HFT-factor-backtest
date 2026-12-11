"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_x_oir_x_ofi_triple: the 15s deep-lead gap weighted by BOTH slow
flow lenses |z_300(oir)| * |z_300(ofi_15s)|, emitted only when BOTH share
the lead sign. ofi is the SECOND leg alongside oir (the R9 single-ofi gate
died; here it confirms within a double-flow cell).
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
    """lead15 * |zo| * |zof| gated on both sharing the gap sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zof = _z(pl.col("ofi_15s"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign()) & (lead15.sign() == zof.sign())
    ).cast(pl.Float64)
    return part.select((lead15 * zo.abs() * zof.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_triple",
    mechanism=(
        "Triple confirmation of the reserve lead: the 15s deep-lead gap "
        "weighted by |z_300(oir)| AND |z_300(ofi_15s)|, emitted only on "
        "rows where BOTH flow lenses share the gap sign; zero otherwise. "
        "This upgrades the admitted fbi_lead_x_oir_agree cell by adding "
        "fast order-flow as an independent second leg. R9 showed ofi_15s "
        "ALONE on the lead collapses out-of-sample, but the "
        "base-dependent conditioner lesson says a second leg that is "
        "redundant alone can still concentrate an already-gated cell. "
        "When reserves led bid, the sustained top-of-book regime is "
        "bid-heavy, AND recent aggressive flow was also net-buying, the "
        "lead is corroborated by queue state AND by executed urgency at "
        "once -- the widest independent confirmation stack available, "
        "predicted to continue in the value's sign direction at 15-300s."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: lead gap with two flow-lens "
        "confirmations (oir + ofi_15s); ofi as second leg alongside "
        "oir, not alone."
    ),
    compute=compute,
)
