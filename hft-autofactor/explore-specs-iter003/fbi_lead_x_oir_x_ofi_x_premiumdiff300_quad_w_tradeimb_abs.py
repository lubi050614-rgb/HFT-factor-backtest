"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_premiumdiff300_quad_w_tradeimb_abs: TRADE-LENS
weighting of the admitted SLOW premium-diff quad (300s first-difference of
iopv_premium as the fourth leg; R15 admission at t 15.33) by
|z_300(trade_imbalance_60s)|, the strongest new R15B fifth-layer lens.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 5    # 5 x 3s rows = 15s lead/lag
DIFF = 100  # 100 x 3s rows = 300s premium differencing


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
    """premiumdiff300 quad (product-weighted, gated) x |taker-flow z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zdp = _z(pl.col("iopv_premium").diff(DIFF), W)  # constructed 300s drift
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zdp.sign())
    ).cast(pl.Float64)
    zt = _z(pl.col("trade_imbalance_60s"), W)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zdp.abs() * agree * zt.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumdiff300_quad_w_tradeimb_abs",
    mechanism=(
        "Trade-lens weighting of the slow premium-diff quad: the "
        "admitted premiumdiff300 quad (15s deep-lead gap gated on oir, "
        "ofi_15s and z_300 of the 300s first difference of "
        "iopv_premium, product-weighted by all three magnitudes; R15 "
        "admission at t 15.33) multiplied by "
        "|z_300(trade_imbalance_60s)| -- the strongest of the three "
        "new fifth-layer lenses proved alive in R15B. The slow leg "
        "integrates minutes of ETF-vs-NAV gap migration along the AP "
        "creation/redemption absorption path; aggressive taker "
        "imbalance stretched in the SAME direction is the executed-"
        "trade footprint of that absorption -- a five-minute drift "
        "whose direction is simultaneously the direction of consumed-"
        "liquidity aggression is the most structurally-confirmed "
        "displacement with real trade-side residency. Taker-neutral "
        "windows carry near-zero weight. Predicted positive RankIC at "
        "15-900s in the lead direction; conflict rows exactly zero; "
        "dedup rho against the unweighted parent and the premiumlevel "
        "lineage is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "trade_imbalance_60s"
    ),
    inspiration=(
        "iter-003 R16D brief direction (2): premiumdiff quad lens "
        "weighting -- trade-lens variant on the admitted slow "
        "premiumdiff300 cell (R15 t 15.33)."
    ),
    compute=compute,
)
