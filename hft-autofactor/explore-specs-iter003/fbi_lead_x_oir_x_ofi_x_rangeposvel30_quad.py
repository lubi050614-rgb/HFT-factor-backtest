"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_x_oir_x_ofi_x_rangeposvel30_quad: alternative velocity window --
the day-range-position velocity measured over 30s (10 rows) instead of 15s
as the fourth leg on the single-lag deep-lead base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
VEL30 = 10   # 10 x 3s rows = 30s range-position diff window
LEAD = 5     # 5 x 3s rows = 15s lead/lag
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
    """lead15 * |zo| * |zof| * |zrv30| gated on shared sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv30 = _z(_range_pos().diff(VEL30), W)       # 30s envelope-travel vel
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrv30.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zrv30.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel30_quad",
    mechanism=(
        "Slower envelope-travel leg: the admitted single-lag deep-lead "
        "base with the fourth leg's velocity window widened from 15s to "
        "30s -- z_300 of the ten-row difference of mid's day-range "
        "position. The half-minute traversal reading averages over quote "
        "bounce and single-snapshot noise, so it agrees with the "
        "minutes-scale reserve lead only when the envelope travel is "
        "sustained rather than a one-tick flick; it lags the 15s leg by "
        "one refresh cycle, trading reaction speed for noise rejection. "
        "The window change shifts the leg's row set relative to the "
        "admitted 15s quad, testing whether the slower anchor reading "
        "survives dedup while keeping the continuation sign. Predicted "
        "positive RankIC at 15-300s in the lead direction; conflict rows "
        "exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (d): alternative velocity window "
        "-- 30s range-position diff instead of 15s on the single-lag "
        "base."
    ),
    compute=compute,
)
