"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_spell_dur: first-passage
duration substrate on the champion base -- the length of the CURRENT
unbroken spell of rows where the term-structure rangeposvel quad agreement
holds, signed by the current slope and weighted by its magnitude.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100              # 100 x 3s rows = 300s trailing z window
VEL = 5              # 5 x 3s rows = 15s velocity lookback / range-pos diff
LEAD15 = 5           # 5 x 3s rows = 15s lag
LEAD30 = 10          # 10 x 3s rows = 30s lag
EPS = 1e-12          # below this day-range the position is undefined (flat)
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(term) x |term| x current unbroken quad-agree spell length."""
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
    )
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off/warm-up rows (agree false OR null) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(agree).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(agree).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * term.sign() * term.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_spell_dur",
    mechanism=(
        "Live spell age of envelope-confirmed propagation: the number of "
        "consecutive 3s rows the term-structure rangeposvel quad "
        "agreement (slope, oir, ofi_15s and day-range-position velocity "
        "all sharing the slope sign) has stayed unbroken, signed by the "
        "current slope and weighted by |slope|; zero outside an active "
        "spell; warm-up null. The trailing-share duration twin mixes "
        "fresh spells with stale ones and scattered agreement with "
        "continuous agreement; the current spell length is the "
        "first-passage duration SINCE the coherence began. A spell "
        "actively lengthening is the propagation regime being re-posted "
        "right now -- each additional unbroken row is another snapshot "
        "at which reserves, regime, flow and anchored-envelope travel "
        "all still lean the same way -- while a broken spell resets to "
        "zero exactly when the structure breaks. Predicted positive "
        "RankIC at 15-900s in the slope direction like the parent "
        "family."
    ),
    info_set="ts_ms, oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (a): episode-duration form on the "
        "rangeposvel quad base -- first-passage spell age of the "
        "round-13 champion term-structure quad agreement."
    ),
    compute=compute,
)
