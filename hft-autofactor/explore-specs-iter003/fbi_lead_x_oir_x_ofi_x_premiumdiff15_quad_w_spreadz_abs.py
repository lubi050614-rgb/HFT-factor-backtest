"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_premiumdiff15_quad_w_spreadz_abs: SPREAD-Z lens
weighting of the admitted FAST premium-diff quad (15s first-difference of
iopv_premium as the fourth leg; R15 admission at t 18.15).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
DIFF = 5   # 5 x 3s rows = 15s premium differencing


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
    """premiumdiff15 quad (product-weighted, gated) x |spread z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zdp = _z(pl.col("iopv_premium").diff(DIFF), W)  # constructed 15s drift
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zdp.sign())
    ).cast(pl.Float64)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zdp.abs() * agree * zsp.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumdiff15_quad_w_spreadz_abs",
    mechanism=(
        "Spread-z lens weighting of the fast premium-diff quad: the "
        "admitted premiumdiff15 quad (15s deep-lead gap gated on oir, "
        "ofi_15s and z_300 of the 15s first difference of iopv_premium, "
        "product-weighted by all three magnitudes; R15 admission at "
        "t 18.15) multiplied once more by "
        "|z_300(quoted_spread_ticks)|. Spread-z is the only weighting "
        "axis that keeps strengthening OOS (retention 1.16-1.84 across "
        "the R14/R15 spread-z composites, peaking at 1.84 in the "
        "premiumlevel lineage): a lead whose direction matches a gap "
        "moving RIGHT NOW carries the tightest temporal coupling of any "
        "premium leg, and when that instantaneous double confirmation "
        "forms under an unusual quoting state (wide = stressed quoting, "
        "tight = competitive urgency) the backdrop is non-routine on "
        "both the drift and liquidity sides. Constant-spread windows "
        "weight neutral zero, concentrating the carrier in rare-spread "
        "episodes. Predicted positive RankIC at 15-300s in the lead "
        "direction; conflict rows exactly zero; dedup rho against the "
        "unweighted parent is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R16D brief direction (2): premiumdiff quad lens "
        "weighting -- spread-z variant on the admitted fast "
        "premiumdiff15 cell (R15 t 18.15)."
    ),
    compute=compute,
)
