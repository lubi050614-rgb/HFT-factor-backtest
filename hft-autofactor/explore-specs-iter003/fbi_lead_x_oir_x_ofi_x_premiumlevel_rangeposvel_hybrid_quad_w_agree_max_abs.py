"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposvel_hybrid_quad_w_agree_max_abs:
max-functional belief swap on the freshly-crowned hybrid champion -- the
product of the gate magnitudes REPLACED by the MAX among the agreeing gate
layers (oir, ofi_15s, hybrid level-x-velocity leg) on agreement rows.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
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
    """lead15 x max(|zo|, |zof|, |hybrid leg|) on agree rows, else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)           # premium LEVEL (state)
    zrv = _z(_range_pos().diff(VEL), W)          # envelope-travel VELOCITY
    leg = zp + zrv                               # level x velocity cross
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == leg.sign())
    ).cast(pl.Float64)
    agree_max = pl.max_horizontal(zo.abs(), zof.abs(), leg.abs())
    return part.select(
        (lead15 * agree_max * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name=(
        "fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposvel_hybrid_quad"
        "_w_agree_max_abs"
    ),
    mechanism=(
        "Max-functional belief swap on the freshly-crowned hybrid "
        "champion: the premiumlevel-rangeposvel hybrid quad (R15 "
        "admission at t 21.08, a true in-library replacement of the "
        "plain premiumlevel quad at rho 0.8804 -- the current richest "
        "premiumlevel-lineage carrier) with the product weight "
        "REPLACED by the MAX among the agreeing gate layers "
        "{z_300(oir), z_300(ofi_15s), |hybrid leg|}, the hybrid leg "
        "being the SUM of the premium-LEVEL z and the day-range-"
        "position VELOCITY z. The max functional isolates hybrid "
        "episodes dominated by a SINGLE stretched conviction axis -- "
        "either the resting regime, the book flow, or the cross leg "
        "itself (gap stretched AND envelope travelling the same way) "
        "-- rather than the breadth-of-joint-conviction rows the "
        "product emphasizes: backed extension whose dominant axis is "
        "the cross leg is displacement confirmed fundamental and "
        "technical at once, from one stretched source. Predicted "
        "positive RankIC at 15-300s in the lead direction; conflict "
        "rows exactly zero; dedup rho against the product-weighted "
        "champion parent is the primary death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, mid_px",
    inspiration=(
        "iter-003 R16D brief direction (4.2): agree_max_abs ports to "
        "the remaining carriers -- the premiumlevel_rangeposvel hybrid "
        "quad that just replaced the plain quad in the library."
    ),
    compute=compute,
)
