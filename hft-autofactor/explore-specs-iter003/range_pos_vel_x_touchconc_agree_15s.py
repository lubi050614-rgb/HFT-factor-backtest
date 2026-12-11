"""Explore-lane prototype spec (iter-003 R10, family R10A).

range_pos_vel_x_touchconc_agree_15s: touch-layer-confirmed envelope velocity
-- the 15s range-position velocity emitted only when z_300(touch-
concentration asymmetry) points the same way. R9B's richest interaction
dimension applied to the range-position anchor.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
W = 100      # 100 x 3s rows = 300s trailing z window
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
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
    """v15 * |z_touchconc| gated on sign agree; warm-up rows null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    zc = _z(_touch_conc_asym(), W)
    agree = (v15.sign() == zc.sign()).cast(pl.Float64)
    return part.select((v15 * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_touchconc_agree_15s",
    mechanism=(
        "Touch-layer-confirmed envelope velocity: the 15s range-position "
        "velocity emitted only when z_300(touch-concentration asymmetry) "
        "points the same way as the travel, weighted by the touch-layer "
        "extremity. The admitted range-position velocity parents were gated "
        "by book-state (oir) and book-delta (ofi_15s) lenses; the touch-"
        "concentration layer -- queue piling at the executable price, R9B's "
        "richest premium interaction dimension (14/14 perfect family) -- is "
        "an independent conditioner untried on anchors. Envelope travel "
        "while the tradeable level is actively stacking size on the same "
        "side is quote-led commitment rather than exhaustion (continuation); "
        "conflict rows are exactly zero. The value carries the travel "
        "direction; predicted positive RankIC at 15-300s."
    ),
    info_set="mid_px, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10A family brief direction 13: port R9B's richest "
        "interaction dimension (touch-concentration agree gate) to the "
        "range-position velocity base."
    ),
    compute=compute,
)
