"""Explore-lane prototype spec (iter-003 R12, family R12D).

range_pos_vel_x_oir_x_touchzvel_triple_15s: envelope-travel velocity
double-confirmed by the book regime AND the executable display migration:
the 15s range-position velocity emitted only when z_300(oir) and the
touch-concentration 15s z-velocity both agree, weighted by both magnitudes.
Display-leg swap of the admitted oir forms; premium-free.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s velocity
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
    """v15 * |z_oir| * |touch zvel| gated on all three signs; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG15)
    agree = ((v15.sign() == zo.sign()) & (v15.sign() == vc.sign())).cast(pl.Float64)
    return part.select((v15 * zo.abs() * vc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_oir_x_touchzvel_triple_15s",
    mechanism=(
        "Book-regime and display-migration double-confirmed envelope "
        "travel: the 15s range-position velocity emitted only when BOTH "
        "z_300(oir) and the touch-concentration 15s z-velocity point the "
        "same way as the travel, weighted by both magnitudes. This is the "
        "display-leg swap of the admitted oir forms: the second confirming "
        "leg is not the raw flow of the admitted triple but the executable "
        "queue migration itself -- travel confirmed simultaneously by "
        "sustained quoting intent and by active size migration at the "
        "tradeable level is the highest-commitment continuation cell on "
        "the range anchor. The joined set (anchor velocity, oir regime, "
        "touch z-velocity) is not covered by any admitted anchor gate. "
        "Single-legged or conflicted rows are exactly zero; the value "
        "carries the travel direction. Predicted positive RankIC at "
        "15-300s."
    ),
    info_set="mid_px, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 9: premium-free anchor extension -- "
        "display-leg swap of the admitted oir agree-gate forms on the "
        "range-position velocity base."
    ),
    compute=compute,
)
