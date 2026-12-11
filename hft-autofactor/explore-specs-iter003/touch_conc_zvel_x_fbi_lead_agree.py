"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zvel_x_fbi_lead_agree: the touch-concentration z-velocity pulse
weighted by |deep-lead gap z| and emitted only when the 15s deep-reserve
lead shares the pulse sign. Axis flip of the admitted
fbi_lead_x_touchconc_agree: the pulse is the carrier, the lead confirms.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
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
    """zvel * |lead15| gated on lead sharing the pulse sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)                     # touch-conc z-velocity (carrier)
    vo = zo - zo.shift(VEL)                     # oir z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)   # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)                 # admitted deep-lead gap
    agree = (zv.sign() == lead15.sign()).cast(pl.Float64)
    return part.select((zv * lead15.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_fbi_lead_agree",
    mechanism=(
        "Reserve-backed queue-piling pulse: the 15s z-velocity of the "
        "touch-concentration asymmetry (the carrier) weighted by "
        "|z_300(deep-lead gap)| and emitted ONLY when the admitted 15s "
        "deep-reserve lead (full-book imbalance velocity 15s ago relative "
        "to oir velocity now, the R8/R10 fbi_lead factor) shares the "
        "pulse's sign. This is the axis flip of the admitted "
        "fbi_lead_x_touchconc_agree (which carries the lead and weights by "
        "the touch LEVEL): here the executable pulse is carried and the "
        "deep reserves that moved first are the confirmatory leg. A touch "
        "pulse that reserves already pre-positioned for is propagation "
        "still arriving at the tradeable tip, so continuation in the "
        "value's sign direction follows. Gate-failure rows are exactly "
        "zero; predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11C direction 5: cross-layer confirmation of the "
        "touch-concentration z-velocity by the admitted fbi_lead "
        "deep-reserve lead gap -- reserves that moved first."
    ),
    compute=compute,
)
