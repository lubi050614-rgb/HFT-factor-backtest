"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_x_premium_momentum_agree: 15s deep-lead gap gated by the ADMITTED
60s premium momentum sharing its sign -- fast deep reserves confirming a slow
premium trend; weighted by the momentum magnitude.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
M = 20     # 20 x 3s rows = 60s momentum window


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
    """lead15 * |mom60| * 1[signs agree]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    agree = (lead15.sign() == mom.sign()).cast(pl.Float64)
    return part.select((lead15 * mom.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_momentum_agree",
    mechanism=(
        "Fast reserves confirming a slow premium program: the 15s deep-lead "
        "factor weighted by the magnitude of the admitted 60s premium "
        "momentum (trailing mean of signed |z|-weighted iopv_velocity z), "
        "emitted ONLY when the two share sign. The momentum leg is the slow "
        "statement -- a premium that has persisted in drifting one way for a "
        "full minute has a program behind it; the deep-lead leg is the fast "
        "statement -- full-book reserves started rebuilding one-sided 15s "
        "before the touch RIGHT NOW. When both agree, the slow trend is "
        "being actively re-confirmed by fresh reserve commitment, the "
        "double-confirmation pattern that superseded champions twice in R9: "
        "persistence (time) x leadership (cross-level order). AP closure "
        "faces both history and fresh queues, so continuation in the value's "
        "sign direction is predicted (POSITIVE RankIC) at 15-300s. Opposed "
        "rows exactly zero."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10D family brief direction 9: admitted premium momentum "
        "(60s) as the slow confirmatory gate on the deep-lead gap."
    ),
    compute=compute,
)
