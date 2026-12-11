"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead30_oir_zvel_diff_15s: the round-8 cross-level lead at a DEEPER
30s lag -- the full-book imbalance z-velocity from 30s AGO minus the
touch imbalance z-velocity NOW, regime-normalized. Maps the lag surface
one notch beyond the admitted 15s lead factor.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 10  # 10 x 3s rows = 30s lead/lag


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
    """z_300( zvel15(fbi, lagged 30s) - zvel15(oir, now) ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    gap = vf_lag - vo
    return part.select(_z(gap, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_oir_zvel_diff_15s",
    mechanism=(
        "Deeper-lag reserve lead: the full-book imbalance z-velocity "
        "measured 30s AGO minus the touch imbalance z-velocity NOW, "
        "regime-normalized against its own trailing distribution. Round "
        "8 established the 15s-lag version of this lead as live at all "
        "five horizons; this factor maps the lag surface one notch "
        "deeper, asking whether the reserve layer's information edge "
        "survives a 30s lead. A persistently POSITIVE value means "
        "patient reserves were already rebuilding one-sided a "
        "half-minute before the executable tip started moving -- slow "
        "queue-reactive positioning whose propagation to the touch "
        "takes longer, so price follows the deep side with a longer "
        "runway. A NEGATIVE value means the touch ran ahead of a deep "
        "book that was already quiet 30s ago -- front-running with a "
        "longer window of non-validation, more prone to snap-back. All "
        "windows are strictly trailing."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 1 (deeper lags of the "
        "admitted R8-D lead factor); lag-surface mapping of cross-level "
        "temporal order."
    ),
    compute=compute,
)
