"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead30_x_oir_agree: the 30s-lag deep-lead gap gated by slow touch
regime -- emitted weighted by |z_300(oir)| only when z_300(oir) shares the
lead sign. Adds the regime leg to the admitted deeper-lag lead.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s lead/lag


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
    """lead30 * |zo| gated on regime/lead sign match; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (lead30.sign() == zo.sign()).cast(pl.Float64)
    return part.select((lead30 * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_agree",
    mechanism=(
        "Slow-regime confirmation of the deeper-lag lead: the 30s-lag "
        "deep-lead gap (admitted as fbi_lead30_oir_zvel_diff_15s at "
        "-0.1465, all five horizons) weighted by |z_300(oir)| and "
        "emitted only where the sustained touch regime shares the lead "
        "sign. A half-minute reserve lead is the slower, more patient "
        "positioning program; its risk is that the touch never validates "
        "it. Requiring the 300s oir regime to point the same way keeps "
        "only episodes where the executable layer has, over minutes, "
        "committed alongside the deep side -- the validated-propagation "
        "subset. As with the admitted 15s oir-agree cell flipping from "
        "its negative ungated parent to positive, the regime-agreement "
        "cell is predicted positive at 15-300s: continuation in the "
        "value's sign direction when every layer agrees."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: 30s-lag lead gap gated by oir "
        "agreement (parent fbi_lead30 admitted; add the regime leg)."
    ),
    compute=compute,
)
