"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead60_oir_zvel_diff_15s: the round-8 cross-level lead at a PATIENT
60s lag -- the full-book imbalance z-velocity from 60s AGO minus the touch
imbalance z-velocity NOW, regime-normalized. Minutes-scale reserve
positioning that precedes the touch by a full minute.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 20  # 20 x 3s rows = 60s lead/lag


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
    """z_300( zvel15(fbi, lagged 60s) - zvel15(oir, now) ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 60s ago
    gap = vf_lag - vo
    return part.select(_z(gap, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead60_oir_zvel_diff_15s",
    mechanism=(
        "Patient reserve lead at a full minute: the full-book imbalance "
        "z-velocity measured 60s AGO minus the touch imbalance "
        "z-velocity NOW, regime-normalized. Where the admitted 15s lead "
        "catches queue-reactive positioning seconds ahead of the touch, "
        "this probes the slowest layer of the lag surface -- reserves "
        "that begin rebuilding one-sided a full minute before the "
        "executable tip responds. Such slow accumulation is the "
        "signature of large programs working an order over time rather "
        "than reacting to the tape; when the deep book has been quietly "
        "one-sided for a minute while the touch is only now waking up, "
        "the displacement has substantial fuel and tends to persist "
        "across minutes (300-900s horizons). A NEGATIVE value means the "
        "touch is moving now while the deep book was already quiet a "
        "minute ago -- a long-unvalidated front-run, highly prone to "
        "fade. Strictly trailing windows."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 2 (60s lag of the "
        "admitted R8-D lead factor); slow institutional accumulation "
        "across the depth layer."
    ),
    compute=compute,
)
