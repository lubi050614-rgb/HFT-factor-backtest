"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead30_x_premium_div: 30s-lag deep-lead gap AGAINST the premium drift,
weighted by |z_300(iopv_premium)| -- reserves leading the convergence direction
half a minute out while the gap keeps drifting unsupported; zero on agreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD30 = 10  # 10 x 3s rows = 30s lead/lag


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
    """lead30 * |z(iopv_premium)| * 1[signs differ]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                       # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD30)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    div = (lead30.sign() != zv.sign()).cast(pl.Float64)
    return part.select((lead30 * zp.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_premium_div",
    mechanism=(
        "Reserves positioned against the premium, seen at the deeper 30s "
        "lag: the 30s-lag deep-lead factor (full-book z-velocity from 30s "
        "AGO minus touch z-velocity NOW, regime-normalized) weighted by "
        "|z_300(iopv_premium)|, emitted ONLY when the lead sign opposes the "
        "premium velocity. This ports the admitted 15s fbi_lead_x_premium_div "
        "convergence cell to the longer lead horizon and re-weights it by the "
        "premium LEVEL stretch rather than velocity: when the gap is drifting "
        "one way but the reserves committed half a minute earlier point the "
        "other way, the drift has no depth-side fuel and the restoration "
        "trade is already pre-positioned one-sided. The |premium z| weight "
        "concentrates the cell where the mispriced gap is large enough for AP "
        "creation/redemption economics to bite, so the ETF mid snaps back "
        "toward the reserve lead. Value carries the lead sign; predicted "
        "NEGATIVE RankIC (reversion against the premium drift) at 15-300s. "
        "Agreement rows are exactly zero."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 2: 30s-lag port of the admitted "
        "fbi_lead_x_premium_div, re-weighted by the premium level z."
    ),
    compute=compute,
)
