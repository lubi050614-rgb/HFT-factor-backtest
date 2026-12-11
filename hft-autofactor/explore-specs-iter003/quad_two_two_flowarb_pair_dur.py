"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_two_two_flowarb_pair_dur: four-layer sign configuration -- trailing
share of rows where live ofi_15s and iopv_velocity z pair AGAINST the two
book layers {oir, touchconc z-velocity}, signed by the flow+arbitrage pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND split share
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
    """sign(flow+arb pair) x share of {ofi,iopv}-vs-{oir,touch} 2-vs-2 rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    nz = (so.abs() + sf.abs() + st.abs() + sp.abs()) == 4.0  # all four decisive
    # flow+arbitrage pair {ofi, iopv} agrees internally; the two book layers
    # {resting oir, executable touch} agree internally in opposition
    fa_split = (nz & (sf == sp) & (so == st) & (sf != so)).cast(pl.Float64)
    share = fa_split.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sf).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_two_two_flowarb_pair_dur",
    mechanism=(
        "Informed-outsiders even split: the trailing-300s share of rows "
        "where the live ofi_15s z-sign and the iopv_velocity z-sign agree "
        "with each other while BOTH local book layers -- the resting oir "
        "z-sign and the executable touch-concentration z-velocity sign -- "
        "agree with each other in the opposite direction, signed by the "
        "flow+arbitrage pair. This is the 2-vs-2 pairing that pits the two "
        "externally-grounded layers (actual executed flow and cross-market "
        "arbitrage pressure tied to the underlying basket) against the two "
        "local quoting layers at once. When both informed outsiders lean "
        "one way for minutes while the whole visible local book leans the "
        "other, the book is stale on both of its levels and must eventually "
        "re-quote into the external pressure: continuation follows the "
        "flow+arbitrage pair, POSITIVE RankIC. Warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (a): decompose the 2-vs-2 share by pairing "
        "-- the {ofi, iopv} informed-outsiders vs {oir, touch} local-book "
        "split, signed by the outsiders."
    ),
    compute=compute,
)
