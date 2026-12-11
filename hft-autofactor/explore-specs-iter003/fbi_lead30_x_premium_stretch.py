"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead30_x_premium_stretch: 30s-lag deep-lead gap emitted ONLY in the
stretched premium regime (|z_300(iopv_premium)| >= 1.5) -- mirror of the 15s
stretch selector at the deeper lag.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD30 = 10  # 10 x 3s rows = 30s lead/lag
EXT = 1.5   # sigma threshold for premium stretch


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
    """lead30 * 1[|zp| >= 1.5]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                       # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD30)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    zp = _z(pl.col("iopv_premium"), W)
    stretch = (zp.abs() >= EXT).cast(pl.Float64)
    return part.select((lead30 * stretch).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_premium_stretch",
    mechanism=(
        "The deeper-lag read on a stretched gap: the 30s-lag deep-lead "
        "factor emitted ONLY when the premium level is stretched beyond "
        "1.5 sigma, exactly zero otherwise -- the mirror of the 15s stretch "
        "selector at the deeper lag. Under stretch, AP creation/redemption "
        "arbitrage is queued but unexecuted, and the direction in which the "
        "deep reserves were already moving HALF A MINUTE earlier is an even "
        "more deliberate statement of how the gap resolves than the 15s "
        "read: slow reserve programs commit earliest and are least likely to "
        "be quote churn. A stretched premium whose full book began "
        "rebuilding toward the drift 30s ago is being validated by the most "
        "patient money; one whose reserves lead against it is queued for "
        "closure. The lag variation also decorrelates from the 15s sibling "
        "per the dedup recipe. Value carries the lead sign; predicted "
        "POSITIVE RankIC (lead direction decides the stretch resolution) at "
        "15-900s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 14: 30s-lag mirror of the "
        "deep-lead stretch-regime selector."
    ),
    compute=compute,
)
