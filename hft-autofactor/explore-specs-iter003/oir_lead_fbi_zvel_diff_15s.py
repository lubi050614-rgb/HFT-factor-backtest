"""Explore-lane prototype spec (iter-003 R9, family R9C).

oir_lead_fbi_zvel_diff_15s: reversed bases of the admitted deep-lead --
the touch imbalance (oir) z-velocity from 15s AGO minus the full-book
imbalance z-velocity NOW. Does the touch imbalance itself lead the deep
book?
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
    """z_300( zvel15(oir, 15s ago) - zvel15(fbi, now) ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo_lag = (zo - zo.shift(VEL)).shift(LEAD)  # touch z-velocity 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    gap = vo_lag - vf
    return part.select(_z(gap, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_lead_fbi_zvel_diff_15s",
    mechanism=(
        "Touch leading the queue, made explicit in time: the touch "
        "imbalance (oir) z-velocity measured 15s AGO minus the "
        "full-book imbalance z-velocity NOW, regime-normalized. This is "
        "the reversed-base twin of the admitted deep-lead factor: where "
        "that one scores reserves-started-first, this scores touch-"
        "started-first. A persistently POSITIVE value means the "
        "executable tip was already rebuilding one-sided 15s before the "
        "broad book began to follow -- urgency at the tradeable level "
        "pulling the depth behind it, a consumption-led move that tends "
        "to continue over seconds. A NEGATIVE value means the broad "
        "book is moving now while the touch was quiet 15s ago -- "
        "support queued deep and not yet surfaced, the classic "
        "lagging-touch setup that resolves when the head catches up or "
        "the depth proves insubstantial. Together with the deep-lead "
        "factor it partitions cross-level temporal order into both "
        "directions."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 6 (reverse-direction "
        "lead -- does the touch imbalance lead the deep book)."
    ),
    compute=compute,
)
