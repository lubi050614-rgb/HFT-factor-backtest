"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_two_two_fast_pair_dur: four-layer sign configuration -- trailing share
of rows where the split is exactly the FAST pair {ofi_15s, touchconc
z-velocity} against the SLOW pair {oir, iopv_velocity z}, signed by the fast
pair direction.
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
    """sign(fast pair) x trailing share of fast-vs-slow 2-vs-2 rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    nz = (so.abs() + sf.abs() + st.abs() + sp.abs()) == 4.0  # all four decisive
    # fast pair {ofi, touch} agrees internally; slow pair {oir, iopv} agrees
    # internally; the two pairs oppose each other
    fast_split = (nz & (sf == st) & (so == sp) & (sf != so)).cast(pl.Float64)
    share = fast_split.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sf).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_two_two_fast_pair_dur",
    mechanism=(
        "Fast-against-slow even split: the trailing-300s share of rows where "
        "the live ofi_15s z-sign and the executable touch-concentration "
        "z-velocity sign agree with each other while the resting oir z-sign "
        "and the iopv_velocity z-sign agree with each other in the OPPOSITE "
        "direction -- the pure fast/costly pair versus slow/display pair "
        "configuration -- signed by the fast pair. Of the three possible "
        "2-vs-2 pairings this is the sharpest regime battle: both layers "
        "that are expensive to fake (live executed flow and the migrating "
        "executable queue) lean one way while both layers that can be "
        "displayed or lag (resting quotes and the slow arbitrage print) lean "
        "the other. When the market spends minutes in this configuration, "
        "the slow pair is the one that must re-quote into the fast pressure, "
        "so continuation follows the fast pair: POSITIVE RankIC. Warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (a): decompose the 2-vs-2 share by pairing "
        "-- the fast {ofi, touch} vs slow {oir, iopv} split, signed by the "
        "costly pair."
    ),
    compute=compute,
)
