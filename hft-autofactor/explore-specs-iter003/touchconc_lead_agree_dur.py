"""Explore-lane prototype spec (iter-003 R11, family R11C).

touchconc_lead_agree_dur: trailing 300s SHARE of rows where the
touch-concentration z-velocity sign agrees with the deep-lead gap sign,
signed by the touch direction -- sustained reserve-to-executable alignment
regime (duration form of the R11C deep-lead confirmation).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND agreement share
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s deep-reserve lead/lag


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


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch vel) x share of rows touch-vs-lead signs agree."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)
    lead15 = _z(vf_lag - vo, W)
    agree = (zv.sign() == lead15.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_lead_agree_dur",
    mechanism=(
        "Sustained reserve-to-executable alignment: the trailing-300s "
        "share of rows where the touch-concentration 15s z-velocity sign "
        "agrees with the admitted deep-lead gap sign (full-book imbalance "
        "velocity 15s ago relative to oir velocity now), signed by the "
        "touch direction. This is the regime-DURATION form of R11C's "
        "deep-lead confirmation: instead of weighting a single pulse by the "
        "lead, it measures how long the reserves-that-moved-first have "
        "kept pointing the same way as the executable touch. Minutes of "
        "continuous reserve-to-touch alignment mark an intent propagation "
        "that is structural and still running, so the direction continues. "
        "Share form: a momentary agreement is noise, a multi-minute one is "
        "a regime. Predicted positive RankIC at 15-900s; warm-up null, "
        "never zero-filled."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11C directions 5 and 6 crossed: duration form of the "
        "deep-lead x touch-concentration confirmation, signed by the "
        "executable touch layer."
    ),
    compute=compute,
)
