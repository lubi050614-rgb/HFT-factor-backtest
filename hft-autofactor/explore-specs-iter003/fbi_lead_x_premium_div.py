"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_x_premium_div: deep-book reserve lead AGAINST an unsupported
premium drift -- the lead weighted by |premium velocity|, emitted only when
the reserves are positioned OPPOSITE the premium (convergence trade); zero
on agreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """lead15 * |z(iopv_velocity)| * 1[signs differ]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    div = (lead15.sign() != zv.sign()).cast(pl.Float64)
    return part.select((lead15 * zv.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_div",
    mechanism=(
        "Reserves positioned against the premium: the 15s deep-lead "
        "factor weighted by the magnitude of regime-normalized premium "
        "velocity (iopv_velocity), emitted ONLY when the two signs "
        "disagree, zero on agreement. This is the premium-flow "
        "divergence cell re-based onto the deep book: when the premium "
        "drifts one way but the RESERVES are already leading the other, "
        "the premium move has no depth-side fuel -- it is a stale-anchor "
        "or thin-quote artifact that the arbitrage/creation mechanism "
        "will restore. Because the reserves have moved first in the "
        "convergence direction, the restoration trade is both one-sided "
        "and pre-positioned, so the ETF mid snaps back toward the "
        "reserve lead. Value carries the lead sign, hence a NEGATIVE "
        "RankIC (reversion against the premium drift). Agreement rows "
        "(premium backed by reserves) are exactly zero -- that is a "
        "continuation regime, not a convergence trade."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R9-C family brief direction 11 (deep-book lead "
        "against an unsupported premium drift; premium_vel_x_oir_div "
        "cell re-based on the reserve lead)."
    ),
    compute=compute,
)
