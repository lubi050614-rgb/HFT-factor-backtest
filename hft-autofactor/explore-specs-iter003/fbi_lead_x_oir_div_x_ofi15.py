"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_x_oir_div_x_ofi15: triple-confirmation upgrade of the admitted 15s
FADE cell (fbi_lead_x_oir_div) with an independent fast aggressor-flow leg:
the unbacked lead is emitted only where z_300(ofi_15s) SHARES the lead sign,
i.e. fresh executed flow is actively chasing the contradicted reserve move.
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
    """lead15 * |zo| * |zof| on fade rows with flow chasing; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    fade = (lead15.sign() == (-1.0 * zo.sign())).cast(pl.Float64)
    bait = (lead15.sign() == zof.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * fade * bait).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_div_x_ofi15",
    mechanism=(
        "Aggressor-bait confirmation of the fade cell: the admitted 15s "
        "fade (deep-lead gap emitted only AGAINST the slow oir regime, "
        "weighted by |z_300(oir)|) further restricted to rows where "
        "z_300(ofi_15s) shares the lead's sign. A reserve move that the "
        "sustained quoting regime still opposes is unbacked positioning; "
        "when fresh aggressive order flow simultaneously CHASES that very "
        "direction, the trap is actively being set -- late aggressors are "
        "buying into liquidity the regime does not support, so the "
        "implied continuation has both the farthest to fall and a ready "
        "reversal fuel (trapped flow needing an exit). The value carries "
        "the lead sign and is predicted NEGATIVE RankIC at 15-60s: high "
        "value marks baited fade episodes whose continuation fails even "
        "more reliably than the parent fade cell."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 1: third independent fast-flow leg "
        "on the admitted R10 fade cell fbi_lead_x_oir_div (-0.1099 at 60s, "
        "3 horizons); ofi_15s chosen over oir-derived legs to dodge the "
        "0.817 watchlist redundancy with fbi_lead_oir_zvel_diff_15s."
    ),
    compute=compute,
)
