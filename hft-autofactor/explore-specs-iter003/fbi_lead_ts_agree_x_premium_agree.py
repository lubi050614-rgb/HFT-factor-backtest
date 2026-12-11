"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_ts_agree_x_premium_agree: TRIPLE confirmation -- the multi-lag
agreement lead cell (15s x 60s lags same sign) further gated by the premium
velocity sharing the lead sign and weighted by |z_300(iopv_premium)|.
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
    """ts_agree cell * |zp| gated on premium-velocity/lead sign match."""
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
    prem_agree = (lead15.sign() == zv.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * lead60.abs() * lag_agree * prem_agree * zp.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree_x_premium_agree",
    mechanism=(
        "Highest-conviction backed displacement: the admitted multi-lag "
        "agreement lead cell (15s-lag lead amplified by the 60s-lag lead "
        "magnitude, emitted only when both lags share sign) further gated by "
        "the premium velocity sharing the lead sign and weighted by "
        "|z_300(iopv_premium)|. Three independent statements must agree: the "
        "deep book led the touch 15s ago, it STILL leads 60s back in the same "
        "direction (persistent layered reserve program), and the premium is "
        "drifting the same way right now. That conjunction is the "
        "textbook backed displacement: reserves queued first across the whole "
        "lag surface, the executable tip lagging behind them, and the ETF "
        "gap already migrating in program direction, with the |premium z| "
        "weight keeping only stretches substantial enough to matter. AP "
        "creation/redemption works against stacked, pre-committed interest, "
        "so continuation in the value's sign direction is predicted "
        "(POSITIVE RankIC). Rows failing ANY gate exactly zero. This is the "
        "double-confirmation recipe that superseded champions twice in R9."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 4: triple join of the admitted "
        "fbi_lead_ts_agree cell with the premium-flow agree vein."
    ),
    compute=compute,
)
