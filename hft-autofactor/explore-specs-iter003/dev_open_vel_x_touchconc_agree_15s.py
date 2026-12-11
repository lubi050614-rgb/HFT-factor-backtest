"""Explore-lane prototype spec (iter-003 R10, family R10A).

dev_open_vel_x_touchconc_agree_15s: touch-layer-confirmed open-anchor
velocity -- the 30s velocity of deviation-from-open (bps) emitted only when
z_300(touch-concentration asymmetry) leans the same way. Ports R9B's richest
premium interaction dimension to the open anchor.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG30 = 10  # 10 x 3s rows = 30s velocity
W = 100     # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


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
    """v30 * |z_touchconc| gated on sign agree; warm-up rows null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zc = _z(_touch_conc_asym(), W)
    agree = (v30.sign() == zc.sign()).cast(pl.Float64)
    return part.select((v30 * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_touchconc_agree_15s",
    mechanism=(
        "Touch-layer-confirmed open-anchor velocity: the 30s velocity of "
        "the deviation from the opening consensus (bps), emitted only when "
        "z_300(touch-concentration asymmetry) leans the same way, weighted "
        "by the touch-layer extremity. Round 9's R9B batch made premium x "
        "touch-concentration the FIRST perfect family (14/14 admitted), "
        "proving the touch layer the richest unexploited interaction "
        "dimension; this ports it from the premium base to the open anchor, "
        "whose velocity under the oir gate was admitted (+0.1616 at 15s). A "
        "stretch from the open still widening while queue size actively "
        "piles at the executable touch on the SAME side is anchor travel "
        "with tradeable-level commitment behind it (continuation); "
        "opposite-touch rows are exactly zero. The value carries the "
        "stretch direction; predicted positive RankIC at 15-300s."
    ),
    info_set="mid_px, open_px, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10A family brief direction 12: port R9B's richest "
        "interaction dimension (touch-concentration agree gate) from "
        "premium to the open-anchor velocity base."
    ),
    compute=compute,
)
