"""Explore-lane prototype spec (iter-003 R8, family R8D).

oir_fbi_zvel_diff_15s: cross-level divergence DYNAMICS -- the 15s
z-velocity of the touch imbalance (oir) MINUS the 15s z-velocity of the
full-book imbalance. Is the executable tip racing ahead of the queue?
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """zvel_15s(oir) - zvel_15s(full-book imbalance); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    return part.select(
        ((zo - zo.shift(LAG)) - (zf - zf.shift(LAG))).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_diff_15s",
    mechanism=(
        "Touch leading the queue, regime-normalized: the difference "
        "between the 15s z-velocity of the touch imbalance (oir) and "
        "the 15s z-velocity of the full-book imbalance. When the "
        "executable tip is rebuilding bid-heavy FASTER than the whole "
        "book (positive divergence), urgency is concentrating where it "
        "actually trades -- front-loaded demand that consumes the ask "
        "stack within seconds, upward continuation at 15-30s; when the "
        "broad book is improving faster than the touch (negative "
        "divergence), support is still queued deep and has not yet "
        "surfaced to the executable levels -- a lagging touch that "
        "either catches up (continuation) or signals the depth is not "
        "serious (fade). Both components are z-scored first, so the "
        "difference compares normalized EDGES, not raw scales. This is "
        "the velocity-of-the-gap question; the admitted "
        "top5_book_div_z/mom factors measure the LEVEL/raw-delta of a "
        "wdi-vs-full gap -- a different derivative on a different "
        "touch column (oir), and oir is preferred over the near-twin "
        "wdi per round-7 collinearity findings."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R8-D family brief direction 3 (touch-imbalance "
        "velocity vs deep-imbalance velocity; touch leading depth or "
        "vice versa); queue-reactive impact (Cont-Stoikov-Talreja "
        "2010) decomposed across layers."
    ),
    compute=compute,
)
