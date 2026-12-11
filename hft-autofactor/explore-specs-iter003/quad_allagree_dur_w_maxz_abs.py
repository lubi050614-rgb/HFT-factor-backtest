"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_allagree_dur_w_maxz_abs: trailing share of rows where ALL FOUR layer
signs {oir, ofi_15s, touchconc z-velocity, iopv_velocity z} align, signed by
the common direction and weighted by the max |z_300| across the four layers.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND all-agree share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """common sign x max layer |z| x all-four-agree share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    zvc = _z(vc, W)
    nz = (so.abs() + sf.abs() + st.abs() + sp.abs()) == 4.0  # all four decisive
    all_agree_b = nz & ((so + sf + st + sp).abs() == 4.0)
    all_agree = all_agree_b.cast(pl.Float64)
    share = all_agree.rolling_mean(window_size=W, min_samples=W)
    # common direction only exists on all-agree rows; neutral elsewhere
    common = (
        pl.when(all_agree_b)
        .then((so + sf + st + sp).sign())
        .otherwise(pl.lit(0.0))
    )
    wmax = pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zp.abs())
    return part.select((share * common * wmax).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_allagree_dur_w_maxz_abs",
    mechanism=(
        "Conviction-scaled perfect consensus: the trailing-300s share of "
        "rows where ALL FOUR layer signs -- resting oir, live ofi_15s, "
        "executable touch-concentration z-velocity and iopv_velocity z -- "
        "point the same way, signed by the common direction and multiplied "
        "by the max |z_300| across the four layers. The admitted odd-man "
        "aggregate covers clean 1-vs-3 states; this is the opposite pole, "
        "the no-dissent state: when resting quotes, executed flow, the "
        "migrating executable queue and cross-market arbitrage pressure all "
        "lean together for minutes, stacked interest keeps pushing the same "
        "way (the round-12 three-layer full-alignment lesson), and minutes "
        "of four-layer alignment inside a stretched regime are the most "
        "committed version of all. The existing admitted alignment factors "
        "use three layers or weight by one layer's magnitude only; this "
        "cell adds the arbitrage layer to the alignment AND weights by the "
        "strongest conviction anywhere in the quartet. Predicted POSITIVE "
        "RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (b): conviction-scaled consensus states -- "
        "the no-dissent pole of the four-layer configuration, extending the "
        "round-12 full-alignment duration recipe to four layers with "
        "max-conviction weighting."
    ),
    compute=compute,
)
