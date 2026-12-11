"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_fbi_lead30_agree: second difference of the
touch-concentration z-score weighted by |30s-lag deep-lead gap z| and
emitted only when the 30s deep-reserve lead shares the acceleration's
sign. Slower-lag sibling of the R11C 15s-lead confirmation.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs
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
    """zaccel * |lead30| gated on lead30 sharing accel sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    vo = zo - zo.shift(VEL)                      # oir z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)                  # 30s deep-reserve lead gap
    agree = (za.sign() == lead30.sign()).cast(pl.Float64)
    return part.select((za * lead30.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_fbi_lead30_agree",
    mechanism=(
        "Reserve-led acceleration on the slower lag: the second difference "
        "of the touch-concentration asymmetry z-score over successive 15s "
        "steps, weighted by |z_300(30s deep-lead gap)| and emitted ONLY "
        "when the 30s-lag full-book velocity lead over oir shares the "
        "acceleration's sign. The 15s-lag sibling confirmed curvature with "
        "the layer that moved first one snapshot earlier; the 30s lag asks "
        "whether the lead survives beyond the fastest refresh cycle -- a "
        "deep book that led bid a full 30s ago while executable "
        "concentration is STILL compounding at the best bid marks a "
        "sustained reserve program whose propagation is mid-flight rather "
        "than a one-snapshot accident, so continuation in the value's sign "
        "direction follows. Gate-failure rows are exactly zero; predicted "
        "positive RankIC at 15-300s."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13B direction (a): fbi_lead agree states as new third "
        "lens on the touch acceleration axis -- the admitted fbi_lead30 "
        "lag variant applied where R11C used the 15s lead."
    ),
    compute=compute,
)
