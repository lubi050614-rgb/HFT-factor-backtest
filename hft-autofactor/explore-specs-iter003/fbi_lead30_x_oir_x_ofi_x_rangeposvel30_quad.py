"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad: DOUBLE-SLOW pairing -- the
30s-lag deep-lead base with the 30s day-range-position velocity as the
fourth leg; the slowest cell of the rangeposvel grid.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
VEL30 = 10   # 10 x 3s rows = 30s range-position diff window
LEAD = 10    # 10 x 3s rows = 30s lead/lag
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
    """lead30 * |zo| * |zof| * |zrv30| gated on shared sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv30 = _z(_range_pos().diff(VEL30), W)       # 30s envelope-travel vel
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zrv30.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * zrv30.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad",
    mechanism=(
        "Double-slow propagation cell: the 30s-lag deep-lead gap gated "
        "on oir, ofi_15s AND the 30s day-range-position velocity all "
        "sharing the lead sign, weighted by all three magnitudes. Both "
        "the base and the anchor leg integrate over half a minute: a "
        "reserve program already thirty seconds old whose envelope "
        "travel is also sustained over thirty seconds is the slowest, "
        "most structural joint state in the rangeposvel grid -- "
        "placement-scale progression rather than any fast quote or flow "
        "artifact. Slow axes pair with slow bases (the admitted "
        "fbi_lead30 x premiumvel / w_oir_abs lineage) and reach the "
        "long horizons the fast cells miss. Predicted positive RankIC "
        "at 15-900s in the lead direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief directions (e)+(d): slow pairing on the "
        "fbi_lead30 base combined with the alternative 30s velocity "
        "window -- the double-slow cell."
    ),
    compute=compute,
)
