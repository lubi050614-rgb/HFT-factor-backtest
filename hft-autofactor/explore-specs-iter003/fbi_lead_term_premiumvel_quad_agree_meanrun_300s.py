"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_term_premiumvel_quad_agree_meanrun_300s: episode-quality substrate --
the MEAN length of consecutive term-structure x premiumvel quad-agreement
episodes in the trailing 300s window, signed by the slope direction
(persistent propagation-speed episodes vs slope flicker).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND mean-run window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD30 = 10  # 10 x 3s rows = 30s lag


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
    """sign(term) x mean length of term-premiumvel agree episodes (rows)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)  # deep vel 15s ago
    vf_lag30 = (zf - zf.shift(VEL)).shift(LEAD30)  # deep vel 30s ago
    lead15 = _z(vf_lag15 - vo, W)
    lead30 = _z(vf_lag30 - vo, W)
    term = lead30 - lead15                          # lag-surface slope
    g = (
        (term.sign() == zo.sign())
        & (term.sign() == zof.sign())
        & (term.sign() == zpv.sign())
    ).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * term.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_premiumvel_quad_agree_meanrun_300s",
    mechanism=(
        "Episode quality of arbitrage-confirmed propagation speed: the "
        "MEAN length of consecutive agreement episodes of the admitted "
        "term-structure x premiumvel quad gate (the lag-surface slope "
        "sign shared by oir, ofi_15s and z_300(iopv_velocity)) inside "
        "the trailing 300s -- agree-row count divided by episode-start "
        "count, signed by the current slope direction. The pulse form "
        "fires on isolated rows where the reserve edge is briefly "
        "steepening with the premium drifting the same way; LONG "
        "episodes mean the propagation speed and the arbitrage-side "
        "drift have stayed jointly confirmed for minutes, a committed "
        "cross-market program that AP creation keeps accommodating. "
        "Short flicker episodes are measurement noise on the lag "
        "surface. Mean run length separates the two: the runs-per-"
        "window episode-quality substrate on the term x premium gate. "
        "Predicted positive RankIC at 15-300s in the slope direction; "
        "warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14B brief directions (a)+(e): episode mean-run of the "
        "premium quad agreement on the admitted term-structure x "
        "premiumvel base."
    ),
    compute=compute,
)
