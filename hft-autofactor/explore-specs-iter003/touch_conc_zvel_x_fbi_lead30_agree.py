"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zvel_x_fbi_lead30_agree: the touch-concentration z-velocity
pulse weighted by |30s-lag deep-lead gap z| and emitted only when the
30s-lag deep-reserve lead shares the pulse sign. Slower-program confirmation
of the executable pulse.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s deep-reserve lead/lag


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
    """zvel * |lead30| gated on the 30s-lag lead sharing pulse sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)                      # touch-conc z-velocity (carrier)
    vo = zo - zo.shift(VEL)                      # oir z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)                  # admitted 30s-lag lead gap
    agree = (zv.sign() == lead30.sign()).cast(pl.Float64)
    return part.select((zv * lead30.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_fbi_lead30_agree",
    mechanism=(
        "Slow-program-backed queue-piling pulse: the 15s z-velocity of the "
        "touch-concentration asymmetry (the carrier) weighted by "
        "|z_300(30s-lag deep-lead gap)| and emitted ONLY when the admitted "
        "30s-lag deep-reserve lead (the fbi_lead30 factor) shares the "
        "pulse's sign. A 30s reserve lead marks a slower program than the "
        "15s lead; when reserves pre-positioned half a minute ago and the "
        "executable touch is only now piling at the tradeable tip, the "
        "propagation chain is long and still running, so continuation in "
        "the value's sign direction follows. Lineage: R11C direction 5 "
        "with the deeper lag, the axis-flipped twin of "
        "fbi_lead30_x_touchconc_agree. Gate-failure rows are exactly "
        "zero; predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R11C direction 5: cross-layer confirmation of the "
        "touch-concentration z-velocity by the admitted fbi_lead30 "
        "deep-reserve lead gap (30s lag)."
    ),
    compute=compute,
)
