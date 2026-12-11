"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_dur: duration form of the admitted
single-lag rangeposvel quad -- trailing-300s SHARE of rows where the 15s
deep-lead gap, oir, ofi_15s and the day-range-position velocity all share
the lead sign, signed by the current lead and weighted by its magnitude.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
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
    """sign(lead15) x |lead15| x trailing share of quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)           # envelope-travel velocity
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrv.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_dur",
    mechanism=(
        "Sustained anchor-confirmed reserve lead: the duration analog of "
        "the admitted fbi_lead_x_oir_x_ofi_x_rangeposvel_quad (R13, NW t "
        "+24.2) -- the trailing-300s SHARE of rows where the 15s "
        "deep-lead gap (full-book z-velocity 15s ago minus touch "
        "z-velocity) has its sign simultaneously shared by the oir "
        "regime, the ofi_15s flow and the z-scored 15s day-range-position "
        "velocity, signed by the current lead and weighted by |lead|. "
        "Where the pulse quad fires on isolated coherent rows, this "
        "measures MINUTES of unbroken agreement: reserves persistently "
        "ahead while quoting intent, aggressor flow and anchored-envelope "
        "travel all keep confirming the same direction -- a structural "
        "propagation regime rather than single pulses. Duration "
        "substrates have beaten instantaneous products in every round "
        "since R12. Predicted positive RankIC at 15-300s in the lead "
        "direction; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (a): duration form on the "
        "rangeposvel quad base -- trailing gate-state share of the "
        "admitted single-lag rangeposvel quad."
    ),
    compute=compute,
)
