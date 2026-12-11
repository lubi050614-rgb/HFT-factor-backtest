"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_premiumlevel_quad_dur_x_spreadz_abs: SPREAD-Z x DURATION composite --
the admitted negative-sign premiumlevel duration champion (trailing share of
four-layer premium-LEVEL agreement, signed and |lead|-weighted) further
weighted by |z_300(quoted_spread_ticks)|, the only live weighting axis.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND gate-state share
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
    """sign(lead) x |lead| x premiumlevel quad-agree share x |spread z|."""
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
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * lead15.sign() * lead15.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_spreadz_abs",
    mechanism=(
        "Spread-z x duration composite on the negative-sign champion: the "
        "admitted premiumlevel duration base (trailing-300s SHARE of rows "
        "where the 15s deep-lead gap sign is shared by oir, ofi_15s and "
        "z_300(iopv_premium), signed by the lead and weighted by |lead15|; "
        "R14 negative-sign champion at -0.1177@15s, rho 0.844 against "
        "fbi_lead_ts_agree at the watchlist wall) multiplied by "
        "|z_300(quoted_spread_ticks)|. The two live axes composed: "
        "duration substrates beat instantaneous products on this gate, "
        "and spread-z is the ONLY weighting axis that keeps strengthening "
        "OOS (retention 1.24-1.82 across all six R14 spread-z "
        "admissions). A minutes-long backed-extension regime that "
        "persists under an UNUSUAL spread state is non-routine: wide "
        "quotes make holding the stretched gap adverse-selection-"
        "expensive, tight quotes mark urgency to trade through it, so "
        "the late-stage exhaustion/reversion against the lead sign "
        "should sharpen; constant-spread windows map to neutral zero. "
        "Predicted NEGATIVE RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R15A brief direction (a): spread-z x duration "
        "composites -- weight the premiumlevel_quad_dur base by "
        "|z_300(quoted_spread_ticks)| to shift coverage away from the "
        "watchlist wall."
    ),
    compute=compute,
)
