"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_x_oir_agree: the 15s deep-lead signal gated by current touch
commitment -- emitted only when the lead's direction matches the sign of
the CURRENT oir (lead and touch pointing the same way); zero on conflict.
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
    """lead15 * 1[sign(lead15) == sign(oir_now)]; conflict rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (lead15.sign() == pl.col("oir").sign()).cast(pl.Float64)
    return part.select((lead15 * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_agree",
    mechanism=(
        "Reserve lead CONFIRMED by present touch commitment: the 15s "
        "deep-lead factor, emitted only on rows where its sign matches "
        "the sign of the CURRENT top-of-book imbalance (oir), exactly "
        "zero otherwise. The lead says the deep book started moving one-"
        "sided before the touch; the gate asks whether the touch has "
        "NOW committed in the same direction. When reserves led bid and "
        "the touch is presently bid-heavy, the propagation is being "
        "validated in real time -- the deep side is both the first "
        "mover and the current winner, the highest-conviction "
        "continuation cell. When the lead and the current touch "
        "disagree, the deep signal is being faded or crossed at the "
        "executable level and the continuation thesis is broken, so "
        "those rows are zeroed rather than scored. The gate therefore "
        "isolates the confirmed-propagation subsample of the admitted "
        "lead factor, trading coverage for conviction."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 7 (lead gated by current "
        "touch commitment agreement)."
    ),
    compute=compute,
)
