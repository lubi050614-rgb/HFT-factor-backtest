"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_x_premium_conc_mismatch: deep-lead gap emitted only while premium
velocity and touch-concentration z-velocity DISAGREE (the admitted mismatch
regime), with the lead pointing WITH the executable touch layer.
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
    """lead15 * |zv| gated on premium/touch mismatch AND lead-with-touch."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(VEL)                      # touch-conc z-velocity
    mismatch = (zv.sign() != vc.sign()).cast(pl.Float64)
    with_touch = (lead15.sign() == vc.sign()).cast(pl.Float64)
    return part.select(
        (lead15 * zv.abs() * mismatch * with_touch).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_conc_mismatch",
    mechanism=(
        "Deep reserves arbitrating a layer dispute toward the touch: the 15s "
        "deep-lead gap weighted by |z_300(iopv_velocity)|, emitted ONLY in "
        "the admitted mismatch regime -- premium velocity and "
        "touch-concentration z-velocity carrying OPPOSITE signs -- AND only "
        "when the lead shares the TOUCH sign. Sustained premium/touch "
        "disagreement means one layer is display rather than intent, and the "
        "admitted duration form showed the dispute resolves toward the "
        "executable layer. Adding the deep book as third witness: when the "
        "reserves that led the touch 15s ago ALSO point with the executable "
        "touch, two independent book layers double-confirm resolution toward "
        "the tradeable queue, leaving the contradicting premium drift exposed "
        "as the artifact. Value carries the lead (= touch) sign; predicted "
        "POSITIVE RankIC at 15-300s. Rows outside the mismatch regime or "
        "with the lead against the touch are exactly zero."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, iopv_velocity, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R10D family brief direction 11: deep-lead as the tie-"
        "breaker inside the admitted premium/touch-concentration mismatch "
        "regime."
    ),
    compute=compute,
)
