"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead30_x_oir_x_ofi_x_rangeposvel_quad: SLOW pairing -- the 30s-lag
deep-lead base with the 15s day-range-position velocity as the fourth leg,
following the admitted fbi_lead30 x premiumvel slow-lag pairing logic.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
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
    """lead30 * |zo| * |zof| * |zrv| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)           # envelope-travel velocity
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zrv.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * zrv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_rangeposvel_quad",
    mechanism=(
        "Slow program meets active envelope travel: the 30s-lag "
        "deep-lead gap (full-book z-velocity from half a minute ago "
        "minus touch z-velocity now) gated on the oir regime, the "
        "ofi_15s flow AND the z-scored 15s day-range-position velocity "
        "all sharing the lead sign, weighted by all three magnitudes. "
        "The admitted fbi_lead30 lineage showed the slow lag pairs best "
        "with slow-integrating confirmation axes (premiumvel, w_oir_abs "
        "at t 32.1); the anchor leg supplies the traded-print expression "
        "-- a half-minute-old reserve program whose direction price is "
        "simultaneously travelling through the anchored day range is "
        "propagation that has already begun, not a stale book artifact. "
        "Coverage shifts vs the fast-base rangeposvel quad by the lag "
        "change. Predicted positive RankIC at 15-900s in the lead "
        "direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (e): slow pairing -- rangeposvel "
        "leg on the fbi_lead30 base, following the admitted fbi_lead30 x "
        "premiumvel slow-lag x slow-axis logic."
    ),
    compute=compute,
)
