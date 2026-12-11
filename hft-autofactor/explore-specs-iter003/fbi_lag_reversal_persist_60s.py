"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lag_reversal_persist_60s: trailing-60s PERSISTENCE of a NEGATIVE lead
(touch ran ahead of a quiet deep book and STAYED unvalidated) --
front-running without reserves, prone to snap-back.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
PWIN = 20  # 20 x 3s rows = 60s persistence window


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
    """z_300( mean_60s( min(lead15, 0) ) ); warm-up null.

    lead15 = z_300( zvel15(fbi, 15s ago) - zvel15(oir, now) ); its
    negative tail is clipped in and averaged over the trailing 60s.
    """
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    neg_lead = (
        pl.when(lead15.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(lead15 < 0.0)
        .then(lead15)
        .otherwise(pl.lit(0.0))
    )
    persist = neg_lead.rolling_mean(window_size=PWIN, min_samples=PWIN)
    return part.select(_z(persist, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lag_reversal_persist_60s",
    mechanism=(
        "Sustained front-running without reserves: the negative tail of "
        "the 15s lead factor, averaged over the trailing 60s and "
        "regime-normalized. A single negative lead reading means the "
        "touch outran a quiet deep book momentarily; a PERSISTENT one -- "
        "the touch still moving while the deep book has stayed quiet for "
        "a full minute -- means the displacement has had ample time to "
        "be validated by reserves and has NOT been. Queue-reactive "
        "theory says executable moves without deep backing are display "
        "or thin-quote driven and snap back once the displayed size is "
        "pulled; the longer the non-validation persists, the more "
        "stretched and reversible the move. The trailing-mean-of-the-"
        "negative-tail form weights both duration and intensity of the "
        "unvalidated state, and is economically the reversal leg of the "
        "admitted lead factor's continuation side. Strictly trailing."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 4 (persistence of "
        "negative lead -- unvalidated front-running and snap-back)."
    ),
    compute=compute,
)
