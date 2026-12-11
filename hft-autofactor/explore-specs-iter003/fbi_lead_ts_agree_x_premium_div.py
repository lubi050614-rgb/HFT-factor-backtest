"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_ts_agree_x_premium_div: multi-lag CONFIRMED lead AGAINST the premium
velocity -- deep leadership persisting across lags while the gap drifts the
other way = maximally unsupported premium; weighted by |z_300(iopv_premium)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD60 = 20  # 20 x 3s rows = 60s lag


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
    """ts_agree cell * |zp| gated on premium-velocity/lead sign mismatch."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)
    vf_lag60 = (zf - zf.shift(VEL)).shift(LEAD60)
    lead15 = _z(vf_lag15 - vo, W)
    lead60 = _z(vf_lag60 - vo, W)
    lag_agree = (lead15.sign() == lead60.sign()).cast(pl.Float64)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    div = (lead15.sign() != zv.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * lead60.abs() * lag_agree * div * zp.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree_x_premium_div",
    mechanism=(
        "Maximally unsupported premium: the admitted multi-lag agreement "
        "lead cell (15s-lag lead amplified by the 60s-lag lead magnitude, "
        "both lags same sign) gated AGAINST the premium velocity and "
        "weighted by |z_300(iopv_premium)|. When the deep book has led the "
        "touch persistently across BOTH lags in one direction while the "
        "premium drifts the OTHER way, the divergence is not a one-snapshot "
        "artifact but a sustained, layered reserve program queued against the "
        "gap -- the strongest possible statement that the displacement has no "
        "depth-side fuel and the convergence trade is pre-positioned one-"
        "sided. This is the div twin of the triple agree cell and the "
        "multi-lag escalation of the admitted fbi_lead_x_premium_div "
        "reversion: persistence across lags should make the restoration "
        "sharper, not weaker. Value carries the lead sign; predicted "
        "NEGATIVE RankIC (reversion against the premium drift) at 15-300s. "
        "Agreement rows exactly zero."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 12: multi-lag confirmed lead "
        "against the premium drift (div twin of the triple agree cell)."
    ),
    compute=compute,
)
