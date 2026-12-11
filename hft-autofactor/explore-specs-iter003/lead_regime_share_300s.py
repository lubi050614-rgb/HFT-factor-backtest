"""Explore-lane prototype spec (iter-003 R9, family R9C).

lead_regime_share_300s: trailing-300s SHARE of snapshots where the deep
book leads the touch (lead > 0) -- a sustained reserve-led regime
indicator, regime-normalized.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD = 5     # 5 x 3s rows = 15s lead/lag
SWIN = 100   # 100 x 3s rows = 300s share window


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
    """z_300( share_300s( lead15 > 0 ) ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    flag = (lead15 > 0.0).cast(pl.Float64)
    share = flag.rolling_mean(window_size=SWIN, min_samples=SWIN)
    return part.select(_z(share, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="lead_regime_share_300s",
    mechanism=(
        "Sustained reserve-led regime: the fraction of the trailing "
        "300s of snapshots in which the 15s deep-lead factor is "
        "positive (deep book leading the touch), regime-normalized. A "
        "single positive lead reading is an event; a high SHARE over a "
        "full five minutes is a regime -- a stretch in which patient "
        "reserves are repeatedly first to move and the executable tip "
        "repeatedly follows, the signature of deliberate one-sided "
        "accumulation being worked over time. In such regimes the "
        "direction of the lead tends to persist, so an elevated share "
        "flags an environment where deep-side continuation is the base "
        "case; a depressed share (touch repeatedly first or no lead) "
        "flags a tape-driven or reserve-lagging environment. Z-scoring "
        "the share scores how reserve-led NOW compares with the recent "
        "past, turning a level into a regime-onset signal. Trailing."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 14 (share of trailing "
        "300s with deep leading touch -- sustained reserve-led regime)."
    ),
    compute=compute,
)
