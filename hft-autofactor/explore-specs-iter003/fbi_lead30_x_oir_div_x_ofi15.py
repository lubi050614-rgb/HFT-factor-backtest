"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead30_x_oir_div_x_ofi15: triple-confirmation upgrade of the admitted
30s-lag FADE cell (fbi_lead30_x_oir_div, -0.1540 at 30s) with an independent
fast aggressor-flow leg: the stale unbacked lead is emitted only where
z_300(ofi_15s) SHARES the lead sign -- fresh flow chasing a 30s-old
contradicted reserve move.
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
    """lead30 * |zo| * |zof| on fade rows with flow chasing; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                       # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    fade = (lead30.sign() == (-1.0 * zo.sign())).cast(pl.Float64)
    bait = (lead30.sign() == zof.sign()).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * fade * bait).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_div_x_ofi15",
    mechanism=(
        "Stale-trap confirmation of the deeper-lag fade: the admitted "
        "30s-lag fade cell (lead emitted only AGAINST the slow oir "
        "regime, weighted by |z_300(oir)|) further restricted to rows "
        "where z_300(ofi_15s) shares the lead's sign. A reserve program "
        "that started half a minute ago and is STILL opposed by the "
        "quoting regime is the most unbacked positioning available, and "
        "when fresh aggressor flow is nonetheless chasing it right now, "
        "the trap has had time to accumulate followers: more trapped "
        "urgency means a larger, more orderly reversal once the "
        "unsupported display gives way. The value carries the lead sign "
        "and predicts NEGATIVE RankIC, strongest near the parent's 30s "
        "peak but spanning 15-300s."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 1: fast-flow third leg on the "
        "admitted R10 30s-lag fade cell fbi_lead30_x_oir_div (-0.1540 at "
        "30s); ofi_15s leg keeps the confirmatory layer independent of "
        "the oir-derived redundancy cluster."
    ),
    compute=compute,
)
