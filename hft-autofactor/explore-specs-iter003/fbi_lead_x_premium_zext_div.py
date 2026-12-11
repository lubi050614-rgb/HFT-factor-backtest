"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_x_premium_zext_div: deep reserves assembling AGAINST a stretched
premium (|z_300(premium)| >= 1.5, lead sign opposite the premium sign) --
imminent AP restoration; weighted by the stretch magnitude; zero otherwise.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
EXT = 1.5  # sigma threshold for premium stretch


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
    """lead15 * |zp| * 1[|zp|>=1.5 & signs differ]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zp = _z(pl.col("iopv_premium"), W)
    gate = ((zp.abs() >= EXT) & (lead15.sign() != zp.sign())).cast(pl.Float64)
    return part.select((lead15 * zp.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_zext_div",
    mechanism=(
        "Restoration pre-positioned against a stretched gap: the 15s "
        "deep-lead factor weighted by |z_300(iopv_premium)|, emitted ONLY "
        "when the premium is stretched beyond 1.5 sigma AND the lead sign "
        "points OPPOSITE the premium level; exactly zero otherwise. A "
        "premium stretched to an extreme already marks where AP "
        "creation/redemption wants to close; when the deep reserves are "
        "simultaneously assembling in the CONVERGENCE direction (leading the "
        "touch against the stretch), the restoration trade is not merely "
        "economically attractive but already queued one-sided. That is the "
        "imminent-close cell: the stretched gap collapses toward the reserve "
        "lead. This combines the two sharpest conditional regimes admitted in "
        "R8/R9 -- the 1.5-sigma premium stretch and the deep-lead divergence "
        "-- and, unlike the ungated-direction stretch selector, takes the "
        "explicit restoration side. Value carries the lead sign (against the "
        "premium); predicted NEGATIVE RankIC at 15-900s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 6: deep-lead divergence cell "
        "restricted to the stretched premium regime (restoration pre-"
        "positioning)."
    ),
    compute=compute,
)
