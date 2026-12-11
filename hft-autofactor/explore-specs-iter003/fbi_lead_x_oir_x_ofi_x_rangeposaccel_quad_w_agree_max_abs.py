"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_rangeposaccel_quad_w_agree_max_abs: max-functional
belief swap on the range-acceleration quad (R15 admission at t 18.75) --
the product of the gate magnitudes REPLACED by the MAX among the agreeing
gate layers on agreement rows.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff step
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
    """lead15 x max(|zo|, |zof|, |z_accel|) on agree rows, else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    pos = _range_pos()
    zra = _z(pos.diff(VEL).diff(VEL), W)           # envelope-travel ACCELERATION
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zra.sign())
    ).cast(pl.Float64)
    agree_max = pl.max_horizontal(zo.abs(), zof.abs(), zra.abs())
    return part.select(
        (lead15 * agree_max * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposaccel_quad_w_agree_max_abs",
    mechanism=(
        "Max-functional belief swap on the range-acceleration quad: "
        "the admitted rangeposaccel quad (R15 admission at t 18.75 -- "
        "15s deep-lead gap gated on oir, ofi_15s and the z-scored "
        "ACCELERATION of the day-range position, product-weighted by "
        "all three magnitudes) with the product weight REPLACED by the "
        "MAX among the agreeing gate layers {z_300(oir), "
        "z_300(ofi_15s), |accel z|}. The kinematic-ladder leg (second "
        "derivative of the anchored envelope travel) marks propagation "
        "gaining momentum -- stop-zone clearance recruiting each next "
        "level; the max functional then asks which single conviction "
        "axis dominates that accelerating regime: a reserve lead "
        "confirmed by acceleration while ONE axis (regime, flow or the "
        "accelerating print itself) is stretched far out on its tail is "
        "breakout momentum concentrated on its dominant dimension, the "
        "costliest configuration to oppose. Predicted positive RankIC "
        "at 15-300s in the lead direction; conflict rows exactly zero; "
        "dedup rho against the product-weighted parent is the primary "
        "death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R16D brief direction (4.3): agree_max_abs ports to "
        "the remaining carriers -- the rangeposaccel quad admitted in "
        "R15D."
    ),
    compute=compute,
)
