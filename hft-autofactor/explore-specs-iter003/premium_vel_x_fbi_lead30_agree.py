"""Explore-lane prototype spec (iter-003 R10, family R10D).

premium_vel_x_fbi_lead30_agree: premium z-velocity gated by the 30s-LAG deep
lead agreeing -- the admitted R9B premium_vel_x_fbi_lead_agree ported from the
15s lag to the 30s lag (independent deeper-reserve leg).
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
    """zv * |z(deep-vel lagged 30s minus touch-vel now)|, sign-gated."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    v_touch = zo - zo.shift(VEL)
    v_deep_lag = (zf - zf.shift(VEL)).shift(LEAD30)
    g = _z(v_deep_lag - v_touch, W)
    agree = (zv.sign() == g.sign()).cast(pl.Float64)
    return part.select((zv * g.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_fbi_lead30_agree",
    mechanism=(
        "Even-patient reserves behind the premium drift: z_300(iopv_velocity) "
        "scaled by the magnitude of the 30s-LAG lead gap -- full-book "
        "imbalance z-velocity from 30s AGO minus touch imbalance z-velocity "
        "NOW -- emitted ONLY when the gap shares the premium velocity's "
        "sign. This is the admitted R9B premium_vel_x_fbi_lead_agree with "
        "the lag doubled: the 15s version captured reserves that committed a "
        "quarter-minute early; the 30s version captures an even earlier, "
        "slower program whose queue was already in place half a minute "
        "before the executable tip began to follow. Such pre-commitment at a "
        "deeper lag marks deliberate placement rather than reactive flow, and "
        "a premium drifting with it has the longest-burning fuel class -- "
        "continuation expected across 15-300s (POSITIVE RankIC). The lag "
        "change is an independent leg per the dedup recipe: the 30s lead "
        "series is the sibling admitted base (fbi_lead30_oir_zvel_diff_15s). "
        "Opposite- or neutral-lead rows exactly zero."
    ),
    info_set="iopv_velocity, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10D family brief direction 10: 30s-lag upgrade of admitted "
        "premium_vel_x_fbi_lead_agree (different lag = independent leg)."
    ),
    compute=compute,
)
