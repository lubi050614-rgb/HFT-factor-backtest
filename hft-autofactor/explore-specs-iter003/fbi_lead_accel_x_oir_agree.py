"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_accel_x_oir_agree: the 15s ACCELERATION of the lead gap
(lead15.diff(5), re-normalized) gated by slow oir agreement -- a lead that
is itself building, in the direction the touch regime supports.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback / accel differencing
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
    """z(lead15.diff(5)) * |zo| gated on regime sharing accel sign; else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    acc = _z(lead15.diff(VEL), W)              # 15s acceleration of the lead
    agree = (acc.sign() == zo.sign()).cast(pl.Float64)
    return part.select((acc * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_x_oir_agree",
    mechanism=(
        "A lead that is itself building: the 15s change of the admitted "
        "15s deep-lead factor (lead15.diff(5), re-normalized against "
        "its own trailing distribution), emitted weighted by "
        "|z_300(oir)| only where the slow touch regime shares the "
        "acceleration's sign. Level and slope carry different "
        "information: a large-but-stable lead is mature and largely "
        "consumed, while an ACCELERATING lead means the deep book's "
        "edge over the touch is widening right now -- fresh reserve "
        "commitment arriving faster than the touch can respond. When "
        "that build points the same way as the sustained quoting "
        "regime, the nascent program has both momentum and executable "
        "cover, predicted positive at 15-300s (continuation in the "
        "value's sign direction), the dynamic analogue of the admitted "
        "oir-agree cell on the lead level."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: 15s acceleration of the lead gap "
        "gated by oir agreement -- a lead that is itself building."
    ),
    compute=compute,
)
