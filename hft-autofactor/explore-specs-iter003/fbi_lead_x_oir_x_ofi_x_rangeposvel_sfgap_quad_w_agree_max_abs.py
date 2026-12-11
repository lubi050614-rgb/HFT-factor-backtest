"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_rangeposvel_sfgap_quad_w_agree_max_abs: max-
functional belief swap on the slow-fast travel-divergence quad (R15
admission at t 14.09) -- the product of the gate magnitudes REPLACED by
the MAX among the agreeing gate layers on agreement rows.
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
    """lead15 x max(|zo|, |zof|, |sfgap|) on agree rows, else 0."""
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
    agree_max = pl.max_horizontal(zo.abs(), zof.abs(), gap.abs())
    return part.select(
        (lead15 * agree_max * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposvel_sfgap_quad_w_agree_max_abs",
    mechanism=(
        "Max-functional belief swap on the slow-fast divergence quad: "
        "the admitted rangeposvel_sfgap quad (R15 admission at "
        "t 14.09 -- 15s deep-lead gap gated on oir, ofi_15s and the "
        "gap between the 15s and the 30s z-readings of the envelope-"
        "travel velocity, product-weighted by all three magnitudes) "
        "with the product weight REPLACED by the MAX among the "
        "agreeing gate layers {z_300(oir), z_300(ofi_15s), |fast-minus-"
        "slow travel gap|}. A positive two-scale gap means the most "
        "recent 15s step is pulling AWAY from the half-minute "
        "integrated travel -- anchored traversal freshly re-"
        "accelerating; the max functional isolates which single "
        "conviction axis dominates that fresh-acceleration regime: "
        "reserves leading while breakout fuel is being added NOW from "
        "one stretched axis (regime, flow or the travel divergence "
        "itself) is the most concentrated propagation commitment. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero; dedup rho against the product-"
        "weighted parent and the acceleration-leg sibling is the "
        "primary death channel."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R16D brief direction (4.3): agree_max_abs ports to "
        "the remaining carriers -- the rangeposvel_sfgap quad admitted "
        "in R15D."
    ),
    compute=compute,
)
