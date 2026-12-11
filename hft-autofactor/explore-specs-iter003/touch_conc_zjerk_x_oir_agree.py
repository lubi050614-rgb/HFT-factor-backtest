"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zjerk_x_oir_agree: the 15s z-jerk (third difference) of the
touch-concentration asymmetry z-score, weighted by |z_300(oir)| and emitted
only when the resting quoting regime shares the jerk's sign. Third kinematic
order after zvel and zaccel, gated on oir.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s step; jerk = three successive 5-row diffs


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
    """d3(touch z) * |z_oir| gated on oir sharing the jerk sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    dz = zc - zc.shift(VEL)
    d2 = dz - dz.shift(VEL)
    d3 = d2 - d2.shift(VEL)
    zo = _z(pl.col("oir"), W)
    agree = (d3.sign() == zo.sign()).cast(pl.Float64)
    return part.select((d3 * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zjerk_x_oir_agree",
    mechanism=(
        "The break-of-curvature itself breaking: the 15s z-jerk (third "
        "difference over successive 15s steps) of the touch-concentration "
        "asymmetry z-score, weighted by |z_300(oir)| and emitted ONLY when "
        "the resting quoting regime shares the jerk's sign; gate-failure "
        "rows are exactly zero. The lineage has climbed the kinematic "
        "orders -- zvel (R10 champion), zaccel (admitted triple) -- and "
        "jerk is the third order: it fires exactly when an ongoing "
        "acceleration SUDDENLY intensifies or flips, the freshest possible "
        "news about executable commitment. Round 7 showed jerk lives on "
        "oir under agreement gating, and here the carrier is the "
        "executable layer itself. A jerk that bends curvature further "
        "bid-side while the resting book already leans bid-side is "
        "urgency surprising the market, so it continues. Predicted "
        "positive RankIC at 15-60s; fast orders decay fast."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir",
    inspiration=(
        "iter-003 R12B direction 2: third kinematic order of the "
        "touch-concentration asymmetry, gated on oir -- mirroring the "
        "R7 jerk ladder idiom (d3 of z over 15s steps)."
    ),
    compute=compute,
)
