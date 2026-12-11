"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangeposlevel_quad: alternative
rangepos dimension -- the range-position LEVEL (z of the position itself,
not its velocity) as the fourth leg on the champion term-structure base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag
EPS = 1e-12  # below this day-range the position is undefined (flat day)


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


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """term * |zo| * |zof| * |zrl| gated on slope and level sharing sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrl = _z(_range_pos(), W)                     # position LEVEL, not motion
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                         # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zrl.sign())
    ).cast(pl.Float64)
    return part.select(
        (term * zo.abs() * zof.abs() * zrl.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangeposlevel_quad",
    mechanism=(
        "Position-state fourth leg: the round-13 champion term-structure "
        "base with the confirming leg switched from range-position "
        "VELOCITY (motion) to range-position LEVEL -- z_300 of mid's "
        "location inside the intraday high-low envelope. The velocity "
        "leg marks travel; the level leg marks RESIDENCY: reserves "
        "steepening while price already sits in the envelope zone on the "
        "same side is a held breakout position, state-like and slower "
        "than any velocity reading, a different dimension of the anchor "
        "family. Unconditionally the standalone range-position level is "
        "contrarian (near day highs drift down), so this cell tests "
        "whether conditioning on a confirmed propagation base flips "
        "residency into continuation -- stop zones already cleared and "
        "held with queued fuel behind them. Predicted positive RankIC at "
        "15-300s in the slope direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (d): alternative rangepos "
        "construction -- range-position LEVEL as the fourth leg on the "
        "champion term-structure base."
    ),
    compute=compute,
)
