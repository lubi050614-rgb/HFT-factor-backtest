"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_x_premium_agree: AGREE twin of the admitted fbi_lead_x_premium_div --
the 15s deep-lead gap weighted by |z_300(iopv_velocity)|, emitted ONLY when the
premium velocity SHARES the lead sign (backed displacement); zero on divergence.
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
    """lead15 * |z(iopv_velocity)| * 1[signs agree]; conflict rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    agree = (lead15.sign() == zv.sign()).cast(pl.Float64)
    return part.select((lead15 * zv.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_agree",
    mechanism=(
        "Reserves pre-positioned WITH the premium drift: the 15s deep-lead "
        "factor weighted by the magnitude of regime-normalized premium "
        "velocity (iopv_velocity), emitted ONLY when the two share sign, "
        "exactly zero on divergence. This is the agree twin of the admitted "
        "fbi_lead_x_premium_div (which owned the opposite-sign convergence "
        "cell): here the deep book started rebuilding one-sided a "
        "quarter-minute BEFORE the executable tip in the SAME direction the "
        "premium is now drifting, so the displacement is backed by patient "
        "reserve commitment that preceded it -- placement programs that queue "
        "deep first and let the gap catch up. An ETF premium moving with "
        "pre-committed full-book fuel is not a stale-anchor artifact; AP "
        "creation/redemption faces real queued interest on the displacement "
        "side, so the drift CONTINUES in the value's sign direction. "
        "Predicted POSITIVE RankIC at 15-300s. Divergence rows (premium "
        "against the lead) are exactly zero -- that regime belongs to the "
        "admitted reversion parent."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10D family brief direction 1: agree twin of the admitted "
        "fbi_lead_x_premium_div join factor (deep-lead x premium), flipping "
        "the divergence gate to continuation."
    ),
    compute=compute,
)
