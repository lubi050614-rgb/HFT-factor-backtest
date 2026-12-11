"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead_x_oir_x_ofi_x_rangeposvel_sfgap_quad: SLOW-FAST divergence fourth
leg -- the gap between the 15s and the 30s envelope-travel z-readings
(recent travel pulling away from the half-minute integrated travel) gates
the single-lag deep-lead base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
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
    """lead15 * |zo| * |zof| * |zrv - zrv30| gated on shared sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    pos = _range_pos()
    zrv = _z(pos.diff(VEL), W)                     # fast (15s) travel reading
    zrv30 = _z(pos.diff(VEL30), W)                 # slow (30s) travel reading
    gap = zrv - zrv30                              # fresh-acceleration gap
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == gap.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * gap.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel_sfgap_quad",
    mechanism=(
        "Slow-fast travel divergence leg: the single-lag deep-lead base "
        "gated on oir, ofi_15s AND the gap between the 15s and the 30s "
        "z-readings of the day-range-position velocity (fast minus "
        "slow), weighted by all three magnitudes. Since the 30s "
        "difference spans the last two 15s steps, a positive gap means "
        "the most recent step is pulling AWAY from the half-minute "
        "integrated travel -- envelope traversal freshly re-accelerating "
        "in that direction -- while a negative gap marks the fast "
        "component lagging behind, i.e. travel being spent. The leg is "
        "a two-scale divergence of the SAME anchor series, a different "
        "row set from the admitted single-scale velocity quads (and "
        "from the pure acceleration leg, which uses non-overlapping "
        "steps): reserves leading while anchored travel freshly "
        "accelerates is breakout fuel being added now. Predicted "
        "positive RankIC at 15-300s in the lead direction; conflict "
        "rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (d): range-position second "
        "derivative -- the rangeposvel-rangeposvel30 slow-fast "
        "divergence form as fourth quad leg."
    ),
    compute=compute,
)
