"""Explore-lane prototype spec (iter-003 R10, family R10D).

premium_lead_agree_dur: DURATION form -- trailing-300s share of rows where the
15s deep-lead sign agrees with the premium velocity sign, signed by the premium
direction (sustained backed-drift regime; no gating, warm-up null).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND agree share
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
    """sign(zv) x trailing share of rows where sign(lead15) == sign(zv)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    agree = (lead15.sign() == zv.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_lead_agree_dur",
    mechanism=(
        "Sustained backed-drift regime: the trailing-300s SHARE of rows where "
        "the 15s deep-lead sign agrees with the premium velocity sign, signed "
        "by the premium direction. The instantaneous agree/div cells (the "
        "admitted join factors) mark single-snapshot alignment between "
        "reserve leadership and the premium drift; the DURATION form measures "
        "whether that alignment has been the persistent state for minutes. A "
        "high share means the deep book has repeatedly positioned first in "
        "the same direction the premium keeps drifting -- a backed-drift "
        "regime in which placement programs and the gap have been moving "
        "together all session, and continuation is the modal resolution. The "
        "share formulation is the distinction: a single aligned snapshot is "
        "noise, multi-minute alignment is a regime (the duration lesson "
        "admitted via premium_conc_mismatch_dur). Warm-up null, no gating; "
        "predicted POSITIVE RankIC at 15-900s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10D family brief direction 13: duration/share form of the "
        "deep-lead x premium-velocity sign agreement (regime-share)."
    ),
    compute=compute,
)
