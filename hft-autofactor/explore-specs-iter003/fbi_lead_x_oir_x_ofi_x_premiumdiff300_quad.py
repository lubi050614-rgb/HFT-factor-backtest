"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_x_oir_x_ofi_x_premiumdiff300_quad: premium-structure window scan --
the 300s first-difference of iopv_premium (z-scored) as the fourth quad leg,
the slow sibling of the admitted premiumdiff60 cell.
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
    """lead15 * |zo| * |zof| * |zdp| gated on shared sign; dp = 300s diff."""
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
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zdp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumdiff300_quad",
    mechanism=(
        "Premium-structure window scan, SLOW cell: the champion-triple "
        "base (15s deep-lead gap gated on the oir regime and the "
        "z_300(ofi_15s) flow, weighted by both magnitudes) with a "
        "fourth leg = z_300 of the 300s first difference of "
        "iopv_premium -- the slow sibling of the admitted premiumdiff60 "
        "quad (t 11.2). The five-minute constructed drift is the "
        "minutes-scale migration of the ETF-vs-NAV gap itself: it "
        "integrates out snapshot churn and isolates the sustained "
        "creation/redemption flow of the AP absorption path, matching "
        "the slow integration horizon of the lead's backing regime. A "
        "lead whose direction matches a gap that has been drifting the "
        "same way for five minutes is the most structurally-confirmed "
        "displacement, so the slow leg should shift weight toward the "
        "300-900s horizons the 60s leg underweights. Predicted "
        "positive RankIC at 15-900s in the lead direction; conflict "
        "rows exactly zero; dedup rho against the premiumdiff60 parent "
        "and the premiumlevel quad is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R15A brief direction (e): premium-structure legs -- "
        "premiumdiff window scan, 300s diff of iopv_premium as the "
        "fourth quad leg."
    ),
    compute=compute,
)
