"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_two_two_ofi_pair_dur: four-layer sign configuration -- trailing share of
rows in ANY two-against-two split across {oir, ofi_15s, touchconc z-velocity,
iopv_velocity z}, signed by the direction of the pair containing the live
executable flow layer ofi_15s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND two-two share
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
    """sign(ofi pair) x trailing share of rows in any 2-vs-2 split."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    nz = (so.abs() + sf.abs() + st.abs() + sp.abs()) == 4.0  # all four decisive
    two_two = (nz & ((so + sf + st + sp) == 0.0)).cast(pl.Float64)
    share = two_two.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sf).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_two_two_ofi_pair_dur",
    mechanism=(
        "Even-split dissent configuration: the trailing-300s share of rows "
        "where the four layer signs -- resting oir, live ofi_15s, executable "
        "touch-concentration z-velocity, and iopv_velocity z -- split "
        "EXACTLY two against two, signed by the direction of the pair that "
        "contains the live flow layer ofi_15s. The admitted one-odd-man "
        "aggregate asks what happens with a clean 1-vs-3 supermajority; this "
        "cell covers the complementary no-majority state. In a perfectly "
        "even split there is no consensus to follow, so the sign rule takes "
        "the side of the pair containing the costliest-to-fake member: the "
        "live executable order stream cannot be displayed the way resting "
        "quotes can, so the pair holding ofi_15s is the pair whose view "
        "survives contact with actual executions. More time spent in "
        "balanced splits with flow on one side predicts continuation toward "
        "the flow pair: POSITIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (a): 2-vs-2 split share of the round-12 "
        "four-layer sign configuration, with the sign set by the pair "
        "containing the executable flow layer."
    ),
    compute=compute,
)
