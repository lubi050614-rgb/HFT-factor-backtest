"""Explore-lane prototype spec (iter-003 R8, family R8D).

fbi_lead_oir_zvel_diff_15s: explicit 15s lead/lag across levels -- the
full-book imbalance z-velocity from 15s AGO minus the touch imbalance
z-velocity NOW, regime-normalized: deep support that has not yet
surfaced to the executable levels.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity AND lead/lag lookback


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
    """z_300( zvel15(fbi, lagged 15s) - zvel15(oir, now) ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)
    vf_lag = (zf - zf.shift(LAG)).shift(LAG)  # deep velocity 15s ago
    gap = vf_lag - vo
    return part.select(_z(gap, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_oir_zvel_diff_15s",
    mechanism=(
        "Deep support on its way to the touch: the full-book imbalance "
        "z-velocity measured 15s AGO minus the touch imbalance "
        "z-velocity NOW, regime-normalized against its own trailing "
        "distribution. A persistently POSITIVE value means the deep "
        "queue was already rebuilding one-sided a quarter-minute before "
        "the executable tip started -- patient reserves moving first, "
        "the hidden-depth lead that precedes touch surfacing: the "
        "executable levels catch up, the imbalance propagates, and "
        "price follows in the deep side's direction. A NEGATIVE value "
        "means the touch ran ahead of a still-quiet deep book 15s ago "
        "and has not been validated since -- front-running without "
        "reserves, prone to snap-back. The explicit cross-level lag is "
        "the distinction: contemporaneous divergence (the sibling "
        "factors) measures who is faster RIGHT NOW; this measures who "
        "STARTED first, the queue-reactive lead/lag structure across "
        "layers. All windows are strictly trailing."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R8-D family brief direction 3 (touch leading depth "
        "or vice versa, explicit lead/lag); hidden-depth signaling "
        "preceding touch surfacing; strictly-causal lag construction."
    ),
    compute=compute,
)
