"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_ts_agree_x_oir_agree: the multi-lag agreement lead factor (the
strongest admitted lead form) further gated by the SLOW touch regime --
emitted weighted by |z_300(oir)| only when the 300s touch-regime z shares
the lead sign.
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
    """ts_agree * |z_300(oir)| gated on regime/lead sign match; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)
    vf_lag60 = (zf - zf.shift(VEL)).shift(LEAD60)
    lead15 = _z(vf_lag15 - vo, W)
    lead60 = _z(vf_lag60 - vo, W)
    lag_agree = (lead15.sign() == lead60.sign()).cast(pl.Float64)
    regime_agree = (lead15.sign() == zo.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * lead60.abs() * lag_agree * zo.abs() * regime_agree)
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree_x_oir_agree",
    mechanism=(
        "Slow-regime confirmation of the strongest admitted lead form: "
        "the multi-lag agreement factor (15s-lag lead amplified by the "
        "60s-lag lead magnitude, emitted when both lags share sign), "
        "further gated by the 300s touch regime and weighted by "
        "|z_300(oir)| -- zero unless the slow oir regime points the "
        "same way as the lead. This upgrades fbi_lead_ts_agree with "
        "the base-dependent conditioner lesson: the confirming leg is "
        "an independent flow lens, not a restatement of the lead. When "
        "the deep book has led persistently across lags AND the "
        "sustained touch regime is stacked in the same direction, the "
        "reserve program is backed at every layer and over a slow "
        "window -- verified propagation, the subset where the lead's "
        "directional information has been confirmed rather than faded. "
        "The parent's negative average RankIC mixes backed with "
        "regime-opposed episodes; the regime-agreement cell is "
        "predicted to flip to positive (continuation in the value's "
        "sign direction), mirroring the admitted fbi_lead_x_oir_agree "
        "flip from its negative ungated parent."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: slow-regime confirmation of the "
        "strongest lead form (ts_agree gated by z_300(oir) agreement); "
        "double-confirmation recipe that superseded twice in R9."
    ),
    compute=compute,
)
