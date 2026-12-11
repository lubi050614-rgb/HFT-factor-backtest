"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_ts_agree: multi-lag CONFIRMATION gate on the deep lead -- the 15s-
lag lead amplified by the 60s-lag lead magnitude, emitted only when BOTH
lags point the same direction (the lead regime confirmed across the lag
surface); zero on disagreement.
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
    """lead15 * |lead60| * 1[signs agree]; conflict rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)
    vf_lag60 = (zf - zf.shift(VEL)).shift(LEAD60)
    lead15 = _z(vf_lag15 - vo, W)
    lead60 = _z(vf_lag60 - vo, W)
    agree = (lead15.sign() == lead60.sign()).cast(pl.Float64)
    return part.select((lead15 * lead60.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree",
    mechanism=(
        "The lead regime confirmed across the lag surface: the 15s-lag "
        "deep-lead factor, amplified by the magnitude of the 60s-lag "
        "lead, emitted ONLY when both lags carry the same sign. Round 7 "
        "established timescale-agreement as the richest confirmation "
        "gate (fast and slow views of the same phenomenon agreeing "
        "marks mature, multi-horizon commitment); here the idea is "
        "ported from the time axis to the LAG axis. If the deep book "
        "leads the touch both 15s back AND 60s back with the same sign, "
        "the reserve positioning is persistent and layered rather than a "
        "one-snapshot artifact -- a sustained one-sided program whose "
        "propagation the touch keeps failing to anticipate, the "
        "highest-conviction continuation cell. Opposite-sign lags mean "
        "the lead flipped or oscillated recently (unstable, conflicting "
        "reserve flow) and are zeroed. Product form scales with the "
        "strength of confirmation on both lags."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 9 (ts_agree idea applied "
        "across lags -- multi-lag confirmation); round-7 ts_agree was "
        "the richest gate family."
    ),
    compute=compute,
)
