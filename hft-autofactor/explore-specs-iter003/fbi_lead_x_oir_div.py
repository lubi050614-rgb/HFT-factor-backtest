"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_x_oir_div: FADE cell -- the 15s deep-lead emitted only AGAINST the
slow oir regime (signs opposite), weighted by |z_300(oir)|. Deep reserves
moving against the quoting regime = unbacked positioning.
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
    """lead15 * |zo| gated on OPPOSITE signs; conflict-rows exactly 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    div = (lead15.sign() == (-1.0 * zo.sign())).cast(pl.Float64)
    return part.select((lead15 * zo.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_div",
    mechanism=(
        "The fade half of the lead: the 15s deep-lead gap emitted only "
        "where the slow touch regime z_300(oir) points AGAINST the lead "
        "(strictly opposite signs), weighted by |z_300(oir)|. This is "
        "the explicit complement of the admitted fbi_lead_x_oir_agree "
        "cell: where that one scores validated propagation, this one "
        "scores unbacked positioning -- reserves that started moving "
        "one-sided while the sustained quoting regime leans the other "
        "way. Such a lead has no executable follow-through; the deep "
        "side is either spoofing liquidity, passively absorbing, or "
        "simply wrong about the direction the touch will take, and its "
        "informational edge should invert. The cell therefore predicts "
        "the OPPOSITE RankIC sign to its agree twin (negative here vs "
        "the agree cell's positive): high value marks a bid-led reserve "
        "move under a bid-weak regime whose implied continuation fails."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: FADE cell -- lead gap against the "
        "oir regime; predict opposite RankIC sign to the agree twin."
    ),
    compute=compute,
)
