"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur: duration form of
the round-13 champion -- trailing-300s SHARE of rows where the term-structure
rangeposvel quad agreement (slope, oir, ofi_15s and the day-range-position
velocity all sharing the slope sign) holds, signed by the current slope and
weighted by its magnitude.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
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
    """sign(term) x |term| x trailing share of term-quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)             # envelope-travel velocity
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)   # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)   # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    agree = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zrv.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * term.sign() * term.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur",
    mechanism=(
        "Sustained envelope-confirmed propagation regime: the duration "
        "analog of the round-13 champion "
        "fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad (+0.1170 "
        "at 15s, NW t +28.8) -- the trailing-300s SHARE of rows where the "
        "propagation-speed slope (lead30 minus lead15 of the deep-reserve "
        "velocity gap) has its sign simultaneously shared by the oir "
        "regime, the ofi_15s flow and the z-scored 15s day-range-position "
        "velocity, signed by the current slope and weighted by |slope|. "
        "The pulse form fires on isolated rows of quad agreement; this "
        "asks whether MINUTES of unbroken four-layer coherence -- the "
        "reserve edge persistently steepening while regime, aggressor "
        "flow and anchored-envelope travel all keep confirming -- is a "
        "structural propagation regime whose continuation conviction "
        "scales with the slope magnitude. Duration substrates have "
        "beaten instantaneous products since R12, and no duration form "
        "of the rangeposvel quad exists. Predicted positive RankIC at "
        "15-300s in the slope direction; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (a): duration form on the "
        "rangeposvel quad base -- trailing gate-state share of the "
        "round-13 champion term-structure rangeposvel quad."
    ),
    compute=compute,
)
